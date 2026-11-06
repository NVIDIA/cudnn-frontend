# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage-free compilation and current-storage launch binding for depthwise."""

import hashlib
import importlib
from math import prod
from pathlib import Path


def compile_depthwise(facts, config):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from cudnn.frost.buffers import DeviceView
    from cudnn.frost.compiled_cache import compile_cached

    name = ("depthwise_half_reuse", "depthwise_half_reuse", "depthwise_fast", "depthwise_scalar")[config.variant]
    module = importlib.import_module("cudnn.conv.cutedsl.depthwise." + name)
    n, c, hi, wi = facts.image.dim
    _, _, ho, wo = facts.output.dim
    shape = (n, hi, wi, c, c, ho, wo, *facts.weight.dim[2:], *facts.stride, *facts.pre_padding, c, False, False, False)
    if config.variant == 3:
        settings = (config.get("threads"), config.get("repeat"))
    else:
        settings = (config.get("rows"), config.get("cols"), config.get("threads"), config.get("vector"), True)
        if config.variant in (0, 1):
            settings += (config.variant == 0,)
    dtype = cutlass.Float16 if facts.image.data_type.name == "HALF" else cutlass.BFloat16
    sizes = tuple(prod(t.dim) for t in facts.bindings)
    declarations = [cute.runtime.make_fake_compact_tensor(dtype, (size,), assumed_align=16) for size in sizes]
    source = hashlib.sha256(Path(module.__file__).read_bytes() + Path(__file__).read_bytes()).hexdigest()
    # Include every baked declaration, but no UIDs, pointers, stream or data.
    key = repr(("conv_depthwise", source, shape, config, tuple((t.dim, t.stride, t.data_type.name) for t in facts.bindings)))
    compiled = compile_cached(module.Depthwise(shape, *settings), *declarations, driver.CUstream(0), cache_key=key, options="--enable-tvm-ffi")

    def launch(operands, workspace, stream):
        addresses = tuple(operand.data_ptr() for operand in operands)
        for tensor, address in zip(facts.bindings, addresses):
            if address % 16:
                raise ValueError(f"conv_depthwise: {tensor.name} requires a 16-byte aligned pointer")
        output, output_size = addresses[-1], sizes[-1] * 2
        for address, size in zip(addresses[:-1], sizes[:-1]):
            if address < output + output_size and output < address + size * 2:
                raise ValueError("conv_depthwise: output storage overlaps an input")
        # The analyzer and shared executor verified compact channels-last
        # storage. Flatten its physical address range, without a tensor copy.
        views = [DeviceView(ptr, (size,), operand.dtype, operand.__dlpack_device__()[1]) for ptr, size, operand in zip(addresses, sizes, operands)]
        compiled(*views, driver.CUstream(stream))

    return launch
