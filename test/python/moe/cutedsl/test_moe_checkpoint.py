# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0

"""Checkpoint layout and buffer reuse for batch-invariant routed experts."""

import pytest
import torch

import cudnn


def checkpoint(recipe, gated=True):
    e, h, i = 3, 544, 96
    n = 2 * i if gated else i
    gen = torch.Generator().manual_seed(17)

    def codes(*shape):
        return torch.randint(256, shape, dtype=torch.uint8, generator=gen)

    kw = dict(recipe=recipe, batch_invariant=True, gated=gated, checkpoint_layout="linear")
    if recipe in ("fp8_per_tensor", "nvfp4"):
        kw["weight_scales"] = (torch.tensor([0.1, 0.2, 0.3]), torch.tensor([0.75, 0.25, 0.125]))
    if recipe == "fp8_per_tensor":
        kw["input_scales"] = (0.3, 0.7)
        return codes(e, n, h).view(torch.float8_e4m3fn), codes(e, h, i).view(torch.float8_e4m3fn), kw
    block = 16 if recipe == "nvfp4" else 32
    kw["block_scales"] = (codes(e, n, h // block), codes(e, h, i // block))
    return codes(e, n, h // 2), codes(e, h, i // 2), kw


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("recipe", ["fp8_per_tensor", "nvfp4", "mxfp4", "mxfp4_mxfp8"])
@pytest.mark.parametrize("gated,gate_first", [(True, False), (True, True), (False, False)])
def test_checkpoint_round_trip(recipe, gated, gate_first):
    a, b, kw = checkpoint(recipe, gated)
    original = a.view(torch.uint8).clone()
    pack = cudnn.ops.moe_prepare_weights(a, b, **kw, gate_first=gate_first, inplace=True)
    first = pack.w1q if recipe == "fp8_per_tensor" else pack.w1
    assert first.data_ptr() == a.data_ptr()
    expected = original
    if gated:
        halves = original.chunk(2, dim=1)
        up, gate = halves[::-1] if gate_first else halves
        expected = torch.cat([part for pair in zip(up.split(8, 1), gate.split(8, 1), strict=True) for part in pair], dim=1)
    assert torch.equal(first.view(torch.uint8), expected)
    restored = pack.restore_weights(gate_first=gate_first)
    assert torch.equal(first.view(torch.uint8), expected)
    assert torch.equal(restored["fc1"].view(torch.uint8), original)
    assert torch.equal(restored["fc2"].view(torch.uint8), b.view(torch.uint8))
    if recipe == "fp8_per_tensor":
        assert torch.equal(pack.s_w1, kw["weight_scales"][0])
        assert torch.equal(pack.s_x, torch.tensor([0.3]))
    else:
        for scale, original_scale in zip(restored["block_scales"], kw["block_scales"], strict=True):
            assert torch.equal(scale, original_scale)
        if recipe == "nvfp4":
            assert torch.equal(pack.w1_alpha, kw["weight_scales"][0])
    recovered = pack.restore_weights(gate_first=gate_first, inplace=True)
    assert recovered["fc1"].data_ptr() == a.data_ptr()
    assert torch.equal(a.view(torch.uint8), original)


@pytest.mark.cpu_only_test
@pytest.mark.L0
@pytest.mark.parametrize("recipe", ["fp8_per_tensor", "nvfp4", "mxfp4", "mxfp4_mxfp8"])
def test_reload_validation_precedes_writes(recipe):
    a, b, kw = checkpoint(recipe)
    prepare = cudnn.ops.moe_prepare_weights
    previous = prepare(a, b, **kw)
    before = a.view(torch.uint8).clone()
    fp8 = recipe == "fp8_per_tensor"
    first = previous.s_w1 if fp8 else previous.w1_sf
    first.zero_()
    old = first.clone()
    if fp8:
        previous.m_inter = torch.empty(2)
    else:
        previous.w2_sf = previous.w2_sf[:, :-1]
    with pytest.raises(ValueError, match="out"):
        prepare(a, b, **kw, inplace=True, out=previous)
    assert torch.equal(first, old)
    assert torch.equal(a.view(torch.uint8), before)
    with pytest.raises(ValueError, match="prepared"):
        prepare(a, b, **dict(kw, checkpoint_layout="prepared"), inplace=True)
    with pytest.raises(ValueError, match="gate_first"):
        prepare(a, b, **dict(kw, gated=False), gate_first=True)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_scale_and_alias_checks():
    prepare = cudnn.ops.moe_prepare_weights
    a, b, kw = checkpoint("fp8_per_tensor")
    original = a.view(torch.uint8).clone()
    for bad in (0.0, -1.0, float("inf"), float("nan"), 1e-40, torch.ones(3, 2)):
        with pytest.raises(ValueError, match="weight_scales"):
            prepare(a, b, **dict(kw, weight_scales=(bad, 1.0)), inplace=True)
    out = prepare(a, b, **kw)
    out.s_w2 = out.s_w1
    with pytest.raises(ValueError, match="alias"):
        prepare(a, b, **kw, inplace=True, out=out)
    assert torch.equal(a.view(torch.uint8), original)
    a, b, kw = checkpoint("nvfp4")
    s1, s2 = kw["block_scales"]
    for bad in ((s1,), (s1, s2.float()), (s1.flatten(1), s2)):
        with pytest.raises((TypeError, ValueError), match="block_scales"):
            prepare(a, b, **dict(kw, block_scales=bad))
    with pytest.raises(ValueError, match="weight_scales"):
        prepare(a, b, **dict(kw, weight_scales=None))
    with pytest.raises(ValueError, match="input_scales"):
        prepare(a, b, **kw, input_scales=(1.0, 2.0))
    with pytest.raises(ValueError, match="checkpoint_layout"):
        prepare(a, b, **dict(kw, checkpoint_layout=None))


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_prepared_scales_and_padding():
    a, b, kw = checkpoint("nvfp4")
    load = cudnn.ops.moe_prepare_weights
    pack = load(a, b, **kw)
    args = dict(kw, checkpoint_layout="prepared", block_scales=(pack.w1_sf, pack.w2_sf), weight_scales=(pack.w1_alpha, pack.w2_alpha))
    for bad in (pack.w1_sf[:, :-1], pack.w1_sf.T.contiguous().T, kw["block_scales"][0]):
        with pytest.raises(ValueError, match="block_scales"):
            load(pack.w1, b, **dict(args, block_scales=(bad, pack.w2_sf)))
    with pytest.raises(ValueError, match="weight_scales"):
        load(pack.w1, b, **dict(args, weight_scales=(1.0, 1.0)))
    # Reusing a dirty destination must clear every padding byte. Check the
    # physical 128x4 order independently of the production offset calculation.
    pack.w2_sf.fill_(255)
    updated = load(a, b, **kw, out=pack)
    sf = kw["block_scales"][1]
    e, rows, cols = sf.shape
    padded = torch.zeros(e, -(-rows // 128) * 128, -(-cols // 4) * 4, dtype=torch.uint8)
    padded[:, :rows, :cols] = sf
    expected = padded.reshape(e, -1, 4, 32, padded.size(2) // 4, 4).permute(0, 1, 4, 3, 2, 5).reshape(e, -1)
    assert updated.w2_sf.data_ptr() == pack.w2_sf.data_ptr()
    assert torch.equal(updated.w2_sf, expected)


@pytest.mark.cpu_only_test
@pytest.mark.L0
def test_checkpoint_rejects_overlapping_weights():
    a, b, kw = checkpoint("fp8_per_tensor")
    original = a.view(torch.uint8).clone()
    with pytest.raises(ValueError, match="alias"):
        cudnn.ops.moe_prepare_weights(a, a.flatten()[: b.numel()].view_as(b), **kw, inplace=True)
    assert torch.equal(a.view(torch.uint8), original)
