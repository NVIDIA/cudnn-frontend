# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Public synthetic declarations and independent depthwise reference inputs."""

import itertools
import torch
import cudnn

from shared_engine_utils import make_graph


def graph_for(*, n=2, c=32, h=9, w=11, r=3, stride=1, pad=1, dtype=cudnn.data_type.HALF, suffix=()):
    return make_graph(image=(n, c, h, w), weight=(c, 1, r, r), stride=(stride, stride), padding=(pad, pad), dtype=dtype, suffix=suffix)


def assignments():
    """Explicit replay domain, independent of the automatic selector."""
    k = cudnn.knob_type
    for variant in (0, 1):
        for rows, cols, threads, vector in itertools.product((2, 4, 8), (1, 2), (64, 128), (2, 4)):
            yield {k.KERNEL_CFG: variant, k.TILE_ROWS: rows, k.TILE_COLS: cols, k.BLOCK_SIZE: threads, k.LOAD_SIZE: vector}
    for rows, cols in ((4, 2), (4, 4), (8, 4)):
        yield {k.KERNEL_CFG: 2, k.TILE_ROWS: rows, k.TILE_COLS: cols, k.BLOCK_SIZE: 64, k.LOAD_SIZE: 4}
    for repeat in (1, 2):
        yield {k.KERNEL_CFG: 3, k.BLOCK_SIZE: 128, k.ARRAY_SIZE_PER_THREAD: repeat}


def facts_for(**kwargs):
    from cudnn.conv.frost.fprop_heuristics import analyze_facts as analyze

    return analyze(graph_for(**kwargs)).require_2d()


def build_depthwise(monkeypatch, *, knobs=None, handle=None, **kwargs):
    from cudnn.engines import manifest
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    monkeypatch.setenv("CUDNN_FRONTEND_ENABLE_FROST_ENGINES", "1")
    graph = graph_for(**kwargs)
    if handle is not None:
        graph._handle = handle
    engine_id = FROST_CONV_FPROP_ID_BASE + 1
    assert manifest.engine_for_id(engine_id).name == "conv_depthwise"
    graph.create_execution_plan(engine_id, knobs)
    graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    assert graph.selected_engine.name == "conv_depthwise"
    assert graph.get_workspace_size() == 0
    return graph


def bindings(graph, *, seed=191003, pattern="random", magnitude=0.2):
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    assert len(tensors) == 3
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
        w /= scales.reshape(-1, 1, 1, 1)
    x, w = (a.to(device="cuda", dtype=dtype, memory_format=torch.channels_last) for a in (x, w))
    y = torch.empty_strided(tensors[-1].dim, tensors[-1].stride, device="cuda", dtype=dtype).fill_(float("nan"))
    # FP32 spatial accumulation without a backend convolution algorithm or TF32.
    node = graph.nodes[0]
    pad, stride = node.params["padding"], node.params["stride"]
    padded = torch.nn.functional.pad(x.float(), (pad[1], pad[1], pad[0], pad[0]))
    expected = torch.zeros(y.shape, device="cuda", dtype=torch.float32)
    for kh in range(w.shape[2]):
        for kw in range(w.shape[3]):
            expected += (
                padded[:, :, kh : kh + y.shape[2] * stride[0] : stride[0], kw : kw + y.shape[3] * stride[1] : stride[1]]
                * w[:, 0, kh, kw].float()[None, :, None, None]
            )
    return dict(zip(tensors, (x, w, y))), expected


def check(actual, expected):
    assert torch.isfinite(actual).all(), "nonfinite or unwritten depthwise output"
    torch.testing.assert_close(actual, expected.to(actual.dtype))
