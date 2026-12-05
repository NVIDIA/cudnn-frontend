# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from test_utils import torch_fork_set_rng

from deepseek_sparse_attention.cutedsl.dsa_utils import expand_mxfp8_scale, make_random_mxfp8_scale, quantize_mxfp8


def _raw_packed_scale(scale: torch.Tensor, *shape: int) -> torch.Tensor:
    return scale.contiguous().view(torch.uint8).view(torch.int32).reshape(*shape)


def _make_problem(rows: int, blocks: int, seed: int):
    heads, dim = 32, 128
    torch.manual_seed(seed)
    q_ref = torch.randn((rows, heads, dim), device="cuda", dtype=torch.float32) * 0.25
    k_ref = torch.randn((blocks, dim), device="cuda", dtype=torch.float32) * 0.25
    q_scale = make_random_mxfp8_scale((rows, heads, dim // 32), device="cuda", seed=seed + 1)
    k_scale = make_random_mxfp8_scale((blocks, dim // 32), device="cuda", seed=seed + 2)
    q = quantize_mxfp8(q_ref, q_scale)
    k = quantize_mxfp8(k_ref, k_scale)
    weights = torch.randn((rows, heads), device="cuda", dtype=torch.float32)
    q_scale_raw = _raw_packed_scale(q_scale, rows, heads)
    k_scale_raw = _raw_packed_scale(k_scale, blocks)
    out = torch.empty((rows, blocks), device="cuda", dtype=torch.float32)
    return q, k, weights, q_scale, k_scale, q_scale_raw, k_scale_raw, out


@pytest.mark.L0
@torch_fork_set_rng(seed=29)
def test_DSA_persistent_mxfp8_scorer_matches_dequant_reference():
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("The persistent MXFP8 scorer currently targets SM100")

    from cuda.bindings import driver as cuda
    from cudnn.deepseek_sparse_attention.score_recompute._interface_sm100 import _dense_indexer_score_persistent_mxfp8

    rows, dim, blocks = 4, 128, 256
    q, k, weights, q_scale, k_scale, q_scale_raw, k_scale_raw, out = _make_problem(rows, blocks, seed=29)

    producer = torch.cuda.current_stream()
    launch_stream = torch.cuda.Stream()
    launch_stream.wait_stream(producer)
    stream = cuda.CUstream(launch_stream.cuda_stream)
    actual = _dense_indexer_score_persistent_mxfp8(
        q,
        k,
        weights,
        q_scale_raw,
        k_scale_raw,
        out=out,
        current_stream=stream,
    )
    producer.wait_stream(launch_stream)
    q_dequant = q.float() * expand_mxfp8_scale(q_scale, dim)
    k_dequant = k.float() * expand_mxfp8_scale(k_scale, dim)
    expected = (torch.einsum("rhd,nd->rhn", q_dequant, k_dequant).relu() * weights.unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-4)


@pytest.mark.L0
@torch_fork_set_rng(seed=31)
def test_DSA_persistent_mxfp8_scorer_is_bitwise_deterministic_across_cached_shapes():
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("The persistent MXFP8 scorer currently targets SM100")

    from cuda.bindings import driver as cuda
    from cudnn.deepseek_sparse_attention.score_recompute import _interface_sm100

    scorer = _interface_sm100._dense_indexer_score_persistent_mxfp8
    scorer.compile_cache.clear()
    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    for rows, blocks, seed in ((4, 256, 31), (8, 512, 37)):
        q, k, weights, _, _, q_scale_raw, k_scale_raw, out = _make_problem(rows, blocks, seed)
        scorer(q, k, weights, q_scale_raw, k_scale_raw, out=out, current_stream=stream)
        expected = out.clone()
        for _ in range(20):
            out.fill_(float("nan"))
            scorer(q, k, weights, q_scale_raw, k_scale_raw, out=out, current_stream=stream)
            assert torch.equal(out, expected)

    assert len(scorer.compile_cache) == 1


@pytest.mark.L0
def test_DSA_persistent_mxfp8_scorer_rejects_unaligned_tiles():
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("The persistent MXFP8 scorer currently targets SM100")

    from cudnn.deepseek_sparse_attention.score_recompute._interface_sm100 import _dense_indexer_score_persistent_mxfp8

    q = torch.empty((3, 32, 128), device="cuda", dtype=torch.float8_e4m3fn)
    k = torch.empty((255, 128), device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.empty((3, 32), device="cuda", dtype=torch.float32)
    q_scale = torch.empty((3, 32), device="cuda", dtype=torch.int32)
    k_scale = torch.empty((255,), device="cuda", dtype=torch.int32)
    out = torch.empty((3, 255), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="rows must be positive and divisible by 4"):
        _dense_indexer_score_persistent_mxfp8(q, k, weights, q_scale, k_scale, out=out)


@pytest.mark.L0
def test_DSA_persistent_mxfp8_scorer_rejects_misaligned_storage_offset():
    if torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("The persistent MXFP8 scorer currently targets SM100")

    from cudnn.deepseek_sparse_attention.score_recompute._interface_sm100 import _dense_indexer_score_persistent_mxfp8

    rows, heads, dim, blocks = 4, 32, 128, 256
    q_storage = torch.empty(rows * heads * dim + 1, device="cuda", dtype=torch.float8_e4m3fn)
    q = q_storage[1:].view(rows, heads, dim)
    k = torch.empty((blocks, dim), device="cuda", dtype=torch.float8_e4m3fn)
    weights = torch.empty((rows, heads), device="cuda", dtype=torch.float32)
    q_scale = torch.empty((rows, heads), device="cuda", dtype=torch.int32)
    k_scale = torch.empty((blocks,), device="cuda", dtype=torch.int32)
    out = torch.empty((rows, blocks), device="cuda", dtype=torch.float32)
    assert q.is_contiguous() and q.data_ptr() % 16 != 0
    with pytest.raises(ValueError, match="q must be 16-byte aligned"):
        _dense_indexer_score_persistent_mxfp8(q, k, weights, q_scale, k_scale, out=out)
