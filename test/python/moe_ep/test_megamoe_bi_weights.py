# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Byte and cache contracts for the gate16/up16 MegaMoE inference weights."""

from dataclasses import replace

import pytest
import torch

from cudnn.moe_ep import BlockScaledTensor
from cudnn.moe_ep._contracts import _ForwardCall
from cudnn.moe_ep._megamoe_backend._bi_weights import BiWeights

pytestmark = [pytest.mark.cpu_only_test, pytest.mark.L0]


def _request(fmt):
    # W8A16 allows H and I that require padding the weight scale planes on both axes.
    experts, hidden, intermediate = 2, 160, 192
    generator = torch.Generator().manual_seed(239)

    def weight(k, n, fc1):
        def random_data(reduction, dtype):
            data = torch.randint(256, (experts * n * reduction + 1,), generator=generator, dtype=torch.uint8)[1:]
            # The K-major FC2 source is deliberately misaligned.
            return (data.view(experts, reduction, n) if fc1 else data.view(experts, n, reduction).transpose(1, 2)).view(dtype)

        if fmt == "bf16":
            return random_data(k, torch.uint8).bfloat16()
        dtype = {"mxfp8": torch.float8_e4m3fn, "mxfp8_e5m2": torch.float8_e5m2}.get(fmt, torch.uint8)
        payload = random_data(k // 2 if dtype == torch.uint8 else k, dtype)
        scales = random_data(k // 16, torch.float8_e4m3fn) if fmt == "nvfp4" else random_data(k // 32, torch.float8_e8m0fnu)
        return BlockScaledTensor(payload, scales, fmt, (experts, k, n), axis=1)

    return _ForwardCall(
        activation=torch.empty(1, hidden, dtype=torch.bfloat16),
        fc1_weight=weight(hidden, 2 * intermediate, True),
        fc2_weight=weight(intermediate, hidden, False),
        topk_idx=torch.zeros(1, 1, dtype=torch.int64),
        topk_weights=torch.ones(1, 1),
        token_count=1,
        device=torch.device("cpu"),
    )


def _expected_scales(scale, order):
    # Address a scale byte directly in the 32 x 4 x 4 atom.
    experts, columns, rows = scale.shape
    column_blocks = (columns + 3) // 4
    plane = torch.zeros(experts, ((rows + 127) // 128) * column_blocks * 512, dtype=torch.uint8)
    r, c = torch.arange(rows)[:, None], torch.arange(columns)
    atom = (r // 128) * column_blocks + c // 4
    offset = atom * 512 + r % 32 * 16 + r % 128 // 32 * 4 + c % 4
    plane[:, offset] = scale.view(torch.uint8).transpose(1, 2)[:, order]
    return plane


@pytest.mark.parametrize(
    "kind,fmt",
    [
        ("bf16", "bf16"),
        ("bf16_nvfp4", "nvfp4"),
        ("bf16_mxfp8_e4m3", "mxfp8"),
        ("bf16_mxfp8_e5m2", "mxfp8_e5m2"),
        ("nvfp4", "nvfp4"),
        ("mxfp4", "mxfp4"),
        ("mxfp4_mxfp8", "mxfp4"),
    ],
)
def test_pack_inference_weights(kind, fmt):
    request = _request(fmt)
    result = BiWeights(kind).prepare(request)
    for name, weight in (("fc1", request.fc1_weight), ("fc2", request.fc2_weight)):
        experts, _, n = weight.shape
        order = torch.arange(n)
        if name == "fc1":
            order = torch.cat([order[start : start + 16] for i in range(0, n // 2, 16) for start in (i, i + n // 2)])
        data = weight if fmt == "bf16" else weight.data
        raw = torch.int16 if fmt == "bf16" else torch.uint8
        payload = result.pop(name + "_weight")
        assert payload.stride() == (n * data.size(1), 1, data.size(1))
        assert payload.data_ptr() % 16 == 0
        assert payload.dtype == (data.dtype if kind.startswith("bf16") else torch.float4_e2m1fn_x2)
        assert torch.equal(payload.view(raw), data.view(raw)[:, :, order])
        if fmt != "bf16":
            scales = result.pop(name + "_weight_sf")
            assert scales.is_contiguous() and scales.data_ptr() % 16 == 0
            assert scales.dtype == (torch.uint8 if kind == "bf16_nvfp4" else weight.scale.dtype)
            assert torch.equal(scales.view(torch.uint8), _expected_scales(weight.scale, order))

    unit_args = {"fc1_alpha", "fc2_alpha"} if fmt == "nvfp4" else set()
    if kind == "nvfp4":
        unit_args.add("fc1_norm_const")
    assert result.keys() == unit_args
    for unit in result.values():
        assert unit.dtype == torch.float32 and torch.equal(unit, torch.ones(experts))


def test_pack_cache_tracks_source_and_version():
    cache = BiWeights("bf16_mxfp8_e4m3")
    request = _request("mxfp8")
    packed = cache.prepare(request)
    assert cache.prepare(request) is packed
    for weight in (request.fc1_weight, request.fc2_weight):
        for tensor in (weight.data, weight.scale):
            tensor.view(torch.uint8).bitwise_xor_(1)
            updated = cache.prepare(request)
            assert updated is not packed
            packed = updated
    # A distinct object can share the same address, version and geometry.
    replacement = replace(request.fc1_weight, data=request.fc1_weight.data.detach())
    assert cache.prepare(replace(request, fc1_weight=replacement)) is not packed


def test_inference_weights_without_versions_are_repacked():
    with torch.inference_mode():
        cache = BiWeights("bf16")
        request = _request("bf16")
        first = cache.prepare(request)
        request.fc1_weight.zero_()
        assert first["fc1_weight"].count_nonzero()
        assert not cache.prepare(request)["fc1_weight"].count_nonzero()


def test_k_major_bf16_negative_view_is_materialized():
    cache = BiWeights("bf16")
    request = _request("bf16")
    weight = request.fc2_weight
    assert weight.stride(1) == 1
    cache.prepare(request)
    # The logical sign can change without changing the object, version or address.
    weight.data = torch._neg_view(weight)
    packed = cache.prepare(request)["fc2_weight"]
    assert not packed.is_neg()
    assert torch.equal(packed, weight)
