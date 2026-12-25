# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage-free small-dense compilation and caller-owned split-K scratch."""

import hashlib
import importlib
from math import prod
from pathlib import Path

from .small_dense_configs import kernel_spec


def compile_small_dense(facts, config, layout):
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from cudnn.frost.buffers import DeviceView
    from cudnn.frost.compiled_cache import compile_cached

    name, settings = kernel_spec(config)
    module = importlib.import_module("cudnn.conv.frost.small_dense." + name)
    n, ci, hi, wi = facts.image.dim
    _, co, ho, wo = facts.output.dim
    shape = (
        n,
        hi,
        wi,
        ci,
        co,
        ho,
        wo,
        *facts.weight.dim[2:],
        *facts.stride,
        *facts.pre_padding,
        facts.groups,
        facts.bias is not None,
        facts.residual is not None,
        facts.relu,
    )
    dtype = cutlass.Float16 if facts.image.data_type.name == "HALF" else cutlass.BFloat16
    sizes = tuple(prod(t.dim) for t in facts.bindings)
    slots = {tensor.uid: i for i, tensor in enumerate(facts.bindings)}
    abi = (facts.image, facts.weight, facts.bias, facts.residual, facts.output)
    declarations = [None if t is None else cute.runtime.make_fake_compact_tensor(dtype, (prod(t.dim),), assumed_align=16) for t in abi]
    sources = Path(module.__file__).read_bytes() + Path(__file__).read_bytes()
    partial_count = 0
    offset = None
    if name == "implicit_gemm_split_k":
        partial_count = settings[4] * n * ho * wo * co
        offset = layout.add(4 * partial_count, align=128)
        declarations.append(cute.runtime.make_fake_compact_tensor(cutlass.Float32, (partial_count,), assumed_align=128))
        helper = importlib.import_module("cudnn.frost.tile_dsl.mma")
        sources += Path(helper.__file__).read_bytes()
    source = hashlib.sha256(sources).hexdigest()
    # Include ordered bindings and intermediates, config and the whole pipeline;
    # current addresses, UIDs, stream and input values are launch-only data.
    key = repr(
        (
            "conv_small_dense",
            source,
            shape,
            config,
            settings,
            tuple((t.dim, t.stride, t.data_type.name) for t in facts.bindings),
            tuple(t.name for t in facts.intermediate_dtypes),
            partial_count,
        )
    )
    compiled = compile_cached(module.SmallDense(shape, *settings), *declarations, driver.CUstream(0), cache_key=key, options="--enable-tvm-ffi")

    def launch(operands, workspace, stream):
        addresses = tuple(operand.data_ptr() for operand in operands)
        for tensor, address in zip(facts.bindings, addresses):
            if address % 16:
                raise ValueError(f"conv_small_dense: {tensor.name} requires a 16-byte aligned pointer")
        output, output_size = addresses[-1], sizes[-1] * 2
        for address, size in zip(addresses[:-1], sizes[:-1]):
            if address < output + output_size and output < address + size * 2:
                raise ValueError("conv_small_dense: output storage overlaps an input")
        views = [DeviceView(ptr, (size,), operand.dtype, operand.__dlpack_device__()[1]) for ptr, size, operand in zip(addresses, sizes, operands)]
        args = [None if tensor is None else views[slots[tensor.uid]] for tensor in abi]
        if partial_count:
            args.append(workspace.view(offset, "float32", (partial_count,)))
        compiled(*args, driver.CUstream(stream))

    return launch
