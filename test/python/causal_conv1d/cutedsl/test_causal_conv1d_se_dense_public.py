# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The public dense SE route on every GPU it admits."""

import pytest
import torch

from test_causal_conv1d_se_persistent import _inputs, _public, _reference_check

pytestmark = [pytest.mark.L0, pytest.mark.gpu_exclusive, pytest.mark.xdist_group(name="gpu_exclusive")]


@pytest.fixture
def dense_gpu():
    from cudnn.causal_conv1d_se.dense import DENSE_CAPABILITIES
    from cudnn.causal_conv1d_se.packed import _require_dsl

    _require_dsl()
    if torch.cuda.get_device_capability() not in DENSE_CAPABILITIES:
        pytest.skip("the public dense SE adapter is qualified on SM80/86/89/90/100/103/107/120")


# Full and partial token tiles of the backward kernel, and a partial channel tile.
@pytest.mark.parametrize("dense_shape", [(2, 32, 256), (2, 96, 264), (3, 300, 1032)])
@pytest.mark.usefixtures("dense_gpu")
def test_dense_gradients(dense_shape):
    batch, tokens, channels = dense_shape
    args = _inputs([tokens] * batch, channels)
    actual = _public(args, dense_shape)
    _reference_check(actual, args, [tokens] * batch)
    # The upstream gradient may be broadcast, as from ``y.sum().backward()``.
    x, w, b, _, _ = args
    from cudnn.ops import causal_conv1d

    y = causal_conv1d(x.view(*dense_shape).transpose(1, 2), w, b, activation="silu", backend="se")
    broadcast = torch.ones((), device=y.device, dtype=y.dtype).expand(y.shape)
    for gradient in torch.autograd.grad(y, (x, w, b), broadcast):
        assert torch.isfinite(gradient).all()


@pytest.mark.usefixtures("dense_gpu")
def test_other_gpus_decline(monkeypatch):
    args = _inputs([32, 32], 256)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (11, 0))
    with pytest.raises(NotImplementedError, match="SM80/86/89/90/100/103/107/120"):
        _public(args, (2, 32, 256))


@pytest.mark.parametrize("capability,declines", [((9, 0), True), ((8, 0), True), ((10, 3), False), ((12, 0), False)])
def test_launch_limit_follows_the_forward_schedule(monkeypatch, capability, declines):
    """Below SM100 the width-four SiLU forward keeps eight-token tiles at every size, so its token limit is lower."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cudnn.ops import causal_conv1d

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    with FakeTensorMode():
        # 38.4M elements, 600,000 tokens: 75,000 eight-token tiles, or 1,172 tiles of 512 tokens.
        x = torch.empty((1, 600_000, 64), device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        weight = torch.empty((64, 4), device=x.device, dtype=x.dtype)
        if declines:
            with pytest.raises(NotImplementedError, match="CUDA grid limits"):
                causal_conv1d(x, weight, activation="silu", backend="se")
        else:
            assert causal_conv1d(x, weight, activation="silu", backend="se").shape == x.shape


@pytest.mark.parametrize(
    "capability,shape,differentiable,declines",
    [
        # 2,097,152 tokens are 8,192 forward tiles of 256 tokens, but 65,536 backward tiles of 32.
        ((10, 0), (1, 2_097_152, 16), False, False),
        ((10, 0), (1, 2_097_152, 16), True, True),
        ((10, 0), (1, 2_097_120, 16), True, False),
        # The persistent backward does not put token tiles in grid.y.
        ((10, 3), (1, 2_097_152, 2048), True, False),
        ((10, 0), (1, 2_097_152, 2048), True, True),
    ],
)
def test_launch_limit_covers_the_tiled_backward(monkeypatch, capability, shape, differentiable, declines):
    """A differentiable call is declined at the forward when its backward could not be launched."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cudnn.ops import causal_conv1d

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    with FakeTensorMode():
        x = torch.empty(shape, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
        weight = torch.empty((shape[2], 4), device=x.device, dtype=x.dtype, requires_grad=differentiable)
        if declines:
            with pytest.raises(NotImplementedError, match="CUDA grid limits"):
                causal_conv1d(x, weight, activation="silu", backend="se")
            with torch.no_grad():
                assert causal_conv1d(x, weight, activation="silu", backend="se").shape == x.shape
        else:
            assert causal_conv1d(x, weight, activation="silu", backend="se").shape == x.shape


@pytest.mark.parametrize(
    "capability,shape,width,dtype,differentiable,declines",
    [
        # Width 64 on up to 256 tokens runs one channel warp per block: 2**31 backward blocks for 2**29 forward blocks.
        ((10, 0), (65536, 32768, 2), 64, torch.float16, True, True),
        ((10, 0), (65536, 32768, 2), 64, torch.float16, False, False),
        ((10, 0), (65536, 32768, 2), 16, torch.float16, True, False),
        # SM100 and SM103 also run one warp for 16-bit width 32.
        ((10, 3), (65536, 32768, 2), 32, torch.bfloat16, True, True),
        ((10, 7), (65536, 32768, 2), 32, torch.bfloat16, True, False),
        # SM86 puts the channel tiles of a short sequence in grid.y, one channel per tile for an odd 16-bit length.
        ((8, 6), (1, 300_000, 8), 4, torch.float16, True, True),
        ((8, 6), (1, 262_140, 8), 4, torch.float16, True, False),
        ((8, 6), (1, 70_000, 7), 4, torch.float16, True, True),
        ((8, 0), (1, 300_000, 8), 4, torch.float16, True, False),
        # SM89 folds 16 FP32 batches into grid.x, with channel tiles in grid.y and batch groups in grid.z.
        ((8, 9), (16, 300_000, 8), 4, torch.float32, True, True),
        ((8, 9), (17, 300_000, 8), 4, torch.float32, True, False),
        ((8, 9), (1_048_576, 4, 8), 4, torch.float32, True, True),
    ],
)
def test_launch_limit_covers_the_ncw_backward(monkeypatch, capability, shape, width, dtype, differentiable, declines):
    """A differentiable NCW call is declined at the forward when its backward could not be launched."""
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cudnn.ops import causal_conv1d

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: capability)
    with FakeTensorMode():
        x = torch.empty(shape, device="cuda", dtype=dtype)
        weight = torch.empty((shape[1], width), device=x.device, dtype=dtype, requires_grad=differentiable)
        if declines:
            with pytest.raises(NotImplementedError, match="CUDA grid limits"):
                causal_conv1d(x, weight, backend="se")
            with torch.no_grad():
                assert causal_conv1d(x, weight, backend="se").shape == x.shape
        else:
            assert causal_conv1d(x, weight, backend="se").shape == x.shape
