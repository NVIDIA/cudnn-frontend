# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public low-channel declarations and a bounded independent FP64 reference."""

from dataclasses import replace

import pytest
import torch
import cudnn

from shared_engine_utils import make_graph
from conv_family_test_utils import ConvFamilyHarness
from cudnn.conv.frost.configs import Config
from cudnn.conv.frost.low_channel_configs import PREFETCH, WINDOW, TCGEN_FLAT, SCHEMA
from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

REGISTER_MMA = Config(0, (("warps_m", 1), ("warps_n", 1), ("tile_m", 32), ("tile_n", 32)))
ROWPAD = Config(2, (("warps_m", 1), ("warps_n", 1), ("tile_m", 64), ("tile_n", 16)))
MODULE_CONFIGS = (TCGEN_FLAT, WINDOW, ROWPAD, PREFETCH, REGISTER_MMA)


def config_id(config):
    """Identify a kernel configuration independently of its catalog position."""
    from cudnn.conv.frost.low_channel_configs import MODULES

    if config is None:
        return "auto"
    return MODULES[config.variant] + "-" + "-".join(f"{name}{value}" for name, value in config.values)


def graph_for(*, n=2, ci=4, co=16, h=33, w=35, r=3, stride=1, pad=1, dtype=cudnn.data_type.HALF, suffix=()):
    return make_graph(image=(n, ci, h, w), weight=(co, ci, r, r), stride=(stride, stride), padding=(pad, pad), dtype=dtype, suffix=suffix)


def facts_for(**kwargs):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts

    return replace(analyze_facts(graph_for(**kwargs)).require_2d(), device_cc=(10, 0))


def require_lane():
    from cudnn.conv.frost.engine_base import _require_runtime
    from cudnn.conv.frost.low_channel_engine import dsl_compiler_error

    cc = torch.cuda.get_device_capability()
    if cc not in ((10, 0), (10, 3), (10, 7)):
        pytest.skip(f"low-channel requires SM100/103/107, got {cc}")
    try:
        _require_runtime("conv_low_channel", cc)
    except NotImplementedError as exc:
        pytest.skip(str(exc))
    error = dsl_compiler_error(cc)
    if error:
        pytest.skip(error)


def build_low_channel(monkeypatch, *, knobs=None, handle=None, **kwargs):
    graph = FAMILY.build(monkeypatch, knobs=knobs, handle=handle, **kwargs)
    assert graph.get_workspace_size() == 0
    return graph


def reference(x, weight, shape, pad, stride):
    # Small test fixtures keep the FP64 oracle bounded. This uses neither a
    # convolution provider nor low-precision matrix multiplication.
    x = torch.nn.functional.pad(x.double(), (pad[1], pad[1], pad[0], pad[0]))
    w = weight.double()
    expected = torch.zeros(shape, device=x.device, dtype=torch.float64)
    for kh in range(w.shape[2]):
        for kw in range(w.shape[3]):
            patch = x[:, :, kh : kh + shape[2] * stride[0] : stride[0], kw : kw + shape[3] * stride[1] : stride[1]]
            expected += torch.einsum("nchw,oc->nohw", patch, w[:, :, kh, kw])
    return expected


def bindings(graph, *, seed=208811, pattern="random", magnitude=0.2):
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    assert len(tensors) in (3, 4)
    dtype = torch.float16 if graph.context.io_data_type == cudnn.data_type.HALF else torch.bfloat16
    generator = torch.Generator(device="cpu").manual_seed(seed)
    x, w = (torch.randn(tuple(t.dim), generator=generator) * magnitude for t in tensors[:2])
    if pattern == "zeros":
        x.zero_()
        w.zero_()
    elif pattern == "constant":
        x.fill_(magnitude)
        w.fill_(-magnitude)
    elif pattern == "border":
        x.zero_()
        x[:, :, 0, 0] = magnitude
        x[:, :, -1, -1] = -magnitude
    elif pattern == "unbalanced":
        scales = (2.0 ** (torch.arange(x.shape[1]) % 9 - 4)).reshape(1, -1, 1, 1)
        x *= scales
        w /= scales
    x, w = (t.to(device="cuda", dtype=dtype, memory_format=torch.channels_last) for t in (x, w))
    y = torch.empty_strided(tensors[-1].dim, tensors[-1].stride, device="cuda", dtype=dtype).fill_(float("nan"))
    node = graph.nodes[0]
    expected = reference(x, w, y.shape, node.params["padding"], node.params["stride"])
    operands = [x, w]
    if len(tensors) == 4:
        bias = (torch.randn(tuple(tensors[2].dim), generator=generator) * magnitude).to(device="cuda", dtype=dtype)
        operands.append(bias)
        expected = expected.float() + bias.float()
    if any(node.params.get("mode") == "relu" for node in graph.nodes[1:]):
        expected = expected.clamp_min(0)
    return dict(zip(tensors, (*operands, y))), expected


def check(actual, expected):
    assert torch.isfinite(actual).all(), "nonfinite or unwritten low-channel output"
    torch.testing.assert_close(actual, expected.to(actual.dtype))


FAMILY = ConvFamilyHarness(
    "conv_low_channel",
    FROST_CONV_FPROP_ID_BASE + 3,
    graph_for,
    bindings,
    check,
    "cudnn.conv.frost.low_channel_engine",
    "ConvLowChannelEngine",
    SCHEMA,
)
