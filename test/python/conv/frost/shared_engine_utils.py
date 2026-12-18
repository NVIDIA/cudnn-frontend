# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Synthetic graph declarations shared by the convolution contract tests."""

from math import prod

import torch
import cudnn


def channels_last(shape):
    stride = [0] * len(shape)
    step = 1
    for axis in (1, *range(len(shape) - 1, 1, -1), 0):
        stride[axis] = step
        step *= shape[axis]
    return tuple(stride)


def make_graph(
    *, image=(2, 6, 7, 9), weight=(12, 3, 3, 3), dtype=None, suffix=(), padding=(1, 1), stride=(1, 1), dilation=(1, 1), override=False, bias_mode="add"
):
    dtype = cudnn.data_type.HALF if dtype is None else dtype
    graph = cudnn.pygraph(
        io_data_type=dtype, intermediate_data_type=cudnn.data_type.FLOAT, compute_data_type=cudnn.data_type.FLOAT, is_override_shape_enabled=override
    )

    def tensor(shape, name):
        return graph.tensor(dim=shape, stride=channels_last(shape), data_type=dtype, name=name)

    x, w = tensor(image, "image"), tensor(weight, "weight")
    current = graph.conv_fprop(x, w, padding=padding, stride=stride, dilation=dilation, name="conv")
    shape = (image[0], weight[0], *((image[i + 2] + 2 * padding[i] - dilation[i] * (weight[i + 2] - 1) - 1) // stride[i] + 1 for i in range(len(padding))))
    current.set_dim(shape).set_stride(channels_last(shape))
    for operation in suffix:
        if operation in ("bias", "residual"):
            other = tensor((1, weight[0], 1, 1) if operation == "bias" else shape, operation)
            current = getattr(graph, bias_mode if operation == "bias" else "add")(current, other, name=operation)
        else:
            current = getattr(graph, operation)(current, name=operation)
        current.set_dim(shape).set_stride(channels_last(shape))
    current.set_output(True).set_data_type(dtype)
    return graph


def fixture_engine():
    from cudnn.conv.frost.configs import Config, ConfigSchema, KnobAxis, Variant
    from cudnn.conv.frost.engine_base import ConvFamilyEngine
    from cudnn.conv.frost.selector import FamilySelector
    from cudnn.engines.engine_ids import FROST_CONV_FPROP_ID_BASE

    schema = ConfigSchema((Variant(0, (KnobAxis("block_size", cudnn.knob_type.BLOCK_SIZE, (64, 128), 64),)),))

    class FixtureEngine(ConvFamilyEngine):
        name = "conv_contract_fixture"
        engine_id = FROST_CONV_FPROP_ID_BASE + 99
        supported_sms = (100, 103, 107)
        selector = FamilySelector(
            schema,
            lambda f: [Config(0, (("block_size", 64),)), Config(0, (("block_size", 128),))],
            lambda f, c: f.image.dim[1] == f.weight.dim[0] == f.weight.dim[1] == 1
            and f.weight.dim[2:] == (1, 1)
            and f.pre_padding == f.post_padding == (0, 0)
            and f.stride == f.dilation == (1, 1)
            and not (f.bias or f.residual or f.relu)
            and f.convolution_mode == cudnn._pybind_module.convolution_mode.CROSS_CORRELATION,
        )

        def compile(self, facts, config, layout):
            from shared_test_kernel import compile_fixture

            return compile_fixture(facts, config, layout)

    return FixtureEngine()


def build_fixture(monkeypatch, *, dtype=cudnn.data_type.HALF, knobs=None, handle=None):
    from cudnn.engines import manifest

    engine = fixture_engine()
    graph = make_graph(image=(1, 1, 7, 9), weight=(1, 1, 1, 1), dtype=dtype, padding=(0, 0))
    if handle is not None:
        graph._handle = handle
    monkeypatch.setattr(manifest, "engines_for", lambda g: [engine])
    graph.create_execution_plan(engine.engine_id, knobs)
    graph.select_plan(0)
    graph.check_support()
    graph.build_plans()
    return graph, engine


def bindings(graph, *, scale=1):
    dtype = torch.float16 if graph.context.io_data_type == cudnn.data_type.HALF else torch.bfloat16
    tensors = sorted((t for t in graph.tensors.values() if not t.is_virtual), key=lambda t: t.uid)
    x = torch.empty_strided(tensors[0].dim, tensors[0].stride, dtype=dtype, device="cuda")
    x.copy_((torch.arange(prod(x.shape), device="cuda", dtype=torch.float32).reshape(x.shape) % 11 - 5) * scale / 8)
    w = torch.full(tensors[1].dim, 0.5 * scale, device="cuda", dtype=dtype)
    y = torch.empty_strided(tensors[2].dim, tensors[2].stride, dtype=dtype, device="cuda").fill_(float("nan"))
    return dict(zip(tensors, (x, w, y))), (x.float() * w.float()).to(dtype)
