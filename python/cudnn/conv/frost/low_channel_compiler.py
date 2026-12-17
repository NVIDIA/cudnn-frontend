# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Declaration-only low-channel compilation and current-storage binding."""

import hashlib
import importlib
from math import prod
from pathlib import Path

from .low_channel_configs import MODULES, SELECTOR, native_settings


def compile_low_channel(facts, config):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from cudnn.frost.buffers import DeviceView
    from cudnn.frost.compiled_cache import compile_cached

    SELECTOR.validate(facts, config)
    module = importlib.import_module("cudnn.conv.frost.low_channel." + MODULES[config.variant])
    n, ci, hi, wi = facts.image.dim
    _, co, ho, wo = facts.output.dim
    shape = (n, hi, wi, ci, co, ho, wo, *facts.weight.dim[2:], *facts.stride, *facts.pre_padding, 1, facts.bias is not None, 0, facts.relu)
    dtype = cutlass.Float16 if facts.image.data_type.name == "HALF" else cutlass.BFloat16
    sizes = tuple(prod(t.dim) for t in facts.bindings)
    declarations = tuple(cute.runtime.make_fake_compact_tensor(dtype, (size,), assumed_align=16) for size in sizes)
    x, w, y = declarations[0], declarations[1], declarations[-1]
    bias = declarations[2] if facts.bias is not None else None
    sources = Path(module.__file__).read_bytes() + Path(__file__).read_bytes()
    if config.variant < 5:
        helper = importlib.import_module("cudnn.frost.tile_dsl.mma")
        sources += Path(helper.__file__).read_bytes()
    source = hashlib.sha256(sources).hexdigest()
    settings = native_settings(config)
    key = repr(("conv_low_channel", source, facts.device_cc, shape, config, settings, tuple((t.dim, t.stride, t.data_type.name) for t in facts.bindings)))
    compiled = compile_cached(module.Conv(shape, *settings), x, w, bias, None, y, driver.CUstream(0), cache_key=key, options="--enable-tvm-ffi")

    def launch(operands, workspace, stream):
        addresses = tuple(operand.data_ptr() for operand in operands)
        for tensor, address in zip(facts.bindings, addresses):
            if address % 16:
                raise ValueError(f"conv_low_channel: {tensor.name} requires a 16-byte aligned pointer")
        output, output_size = addresses[-1], sizes[-1] * 2
        for address, size in zip(addresses[:-1], sizes[:-1]):
            if address < output + output_size and output < address + size * 2:
                raise ValueError("conv_low_channel: output storage overlaps an input")
        # Compact channels-last storage was checked by the analyzer and binder.
        # These are physical views over current addresses, never copies.
        views = tuple(DeviceView(ptr, (size,), operand.dtype, operand.__dlpack_device__()[1]) for ptr, size, operand in zip(addresses, sizes, operands))
        x, w, y = views[0], views[1], views[-1]
        bias = views[2] if facts.bias is not None else None
        compiled(x, w, bias, None, y, driver.CUstream(stream))

    return launch
