# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bind XLA buffers to a Frost linear-attention plan's host."""

import copy
from functools import partial
import inspect
import math

import cutlass as ct
import cutlass.cute as cute

from cudnn.frost.buffers import DeviceView

DTYPES = dict(BFLOAT16="bfloat16", HALF="float16", FLOAT="float32", INT32="int32", INT64="int64")
CUTE_TYPES = dict(int32=ct.Int32, int64=ct.Int64, float32=ct.Float32, float16=ct.Float16, bfloat16=ct.BFloat16)


def contiguous_view(pointer, shape):
    return cute.make_tensor(pointer, cute.make_layout(shape, stride=tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))))


class Regions:
    """The plan's workspace regions, answering the plan's carve."""

    def __init__(self, views):
        self.views = views

    def carve(self, plan):
        return self.views


class Recorded:
    """What a builder passed to compile and what the plan launched it with; nothing is compiled or launched."""

    def __init__(self, host, *args, **options):
        self.host = host
        self.compiled = inspect.signature(host).bind(*args).arguments

    def __call__(self, *arguments):
        self.launched = arguments


def make_launcher(plan, names, **settings):
    plan.bind(names)
    recorded = copy.copy(plan)
    for name, value in settings.items():
        setattr(recorded, name, value)
    for name, value in vars(plan).items():
        if name.startswith("build_"):
            setattr(recorded, name, partial(value, compile_host=Recorded))
    ports = plan.node.inputs | plan.node.outputs
    shapes = [DeviceView(256, ports[name].dim, DTYPES[ports[name].get_data_type().name], plan.device) for name in names]
    recorded.run(shapes, Regions([DeviceView(256, shape, dtype, plan.device) for name, offset, dtype, shape in plan.workspace_regions]), 0)

    def launch(stream, *buffers):
        def bind(record):
            parameters = inspect.signature(record.host).parameters
            runtime = [name for name, parameter in parameters.items() if "Constexpr" not in str(parameter.annotation)]
            floats = [name for name, parameter in parameters.items() if parameter.annotation is ct.Float32]
            defaults = {name: parameter.default for name, parameter in parameters.items() if parameter.default is not inspect.Parameter.empty}
            config = {name: value for name, value in record.compiled.items() if name not in runtime}
            rows = [
                name
                for name, buffer in zip(runtime, record.launched)
                if hasattr(buffer, "shape") and buffer.shape[0] != 1 and record.compiled[name].shape[0] == 1
            ]

            def call_host(*arguments):
                args = dict(defaults)
                args.update(zip(runtime, arguments))
                args.update(config, stream=stream)
                for name in rows:
                    args[name] = contiguous_view(args[name].iterator, (1, *args[name].shape[1:]))
                # Int32 arguments stay Python ints, so a view sized by one is static: as a constant of run-time type the extent
                # fails to compile once a host re-derives a view from it (the GDN and Mamba-2 prefill hosts do).
                for name in floats:
                    args[name] = ct.Float32(args[name])
                record.host(**{name: args[name] for name in parameters})

            return call_host

        bound = copy.copy(recorded)
        for name, value in vars(recorded).items():
            if isinstance(value, Recorded):
                setattr(bound, name, bind(value))
            elif isinstance(value, tuple) and value and isinstance(value[0], Recorded):
                setattr(bound, name, (bind(value[0]), *value[1:]))
        workspace = buffers[-1]
        regions = [
            contiguous_view(cute.recast_ptr(workspace.iterator + offset, dtype=CUTE_TYPES[dtype]), shape)
            for name, offset, dtype, shape in plan.workspace_regions
        ]
        bound.run(buffers[:-1], Regions(regions), 0)

    return launch
