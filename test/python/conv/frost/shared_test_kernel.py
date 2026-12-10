# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Test-only one-channel 1x1 convolution; imported after the engine's gates."""

from math import prod

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver

from cudnn.frost.compiled_cache import compile_cached


@cute.kernel
def _multiply(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, scratch: cute.Tensor, count: cutlass.Constexpr):
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    index = block * cute.size(cute.arch.block_dim()) + thread
    if index < count:
        value = x[index].to(cutlass.Float32) * w[0].to(cutlass.Float32)
        scratch[index] = value.to(y.element_type)
        y[index] = scratch[index]


_multiply.set_name_prefix("cudnn", remove_cutlass_symbol=True)


@cute.jit
def _launch(x: cute.Tensor, w: cute.Tensor, y: cute.Tensor, scratch: cute.Tensor, count: cutlass.Constexpr, block: cutlass.Constexpr, stream: driver.CUstream):
    _multiply(x, w, y, scratch, count).launch(grid=((count + block - 1) // block, 1, 1), block=(block, 1, 1), stream=stream)


def compile_fixture(facts, config, layout):
    dtype = cutlass.Float16 if facts.image.data_type.name == "HALF" else cutlass.BFloat16
    count = prod(facts.image.dim)
    block = config.get("block_size")
    offset = layout.add(count * 2)
    fake = cute.runtime.make_fake_compact_tensor(dtype, (count,), assumed_align=2)
    scalar = cute.runtime.make_fake_compact_tensor(dtype, (1,), assumed_align=2)
    # Plain declaration arguments keep the persistent cache reloadable. The
    # template's source and this test source are part of the explicit key.
    import hashlib
    from pathlib import Path

    source = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    compiled = compile_cached(
        _launch,
        fake,
        scalar,
        fake,
        fake,
        count,
        block,
        driver.CUstream(0),
        cache_key=f"conv-contract:{source}:{dtype}:{count}:{block}",
        options="--enable-tvm-ffi",
    )

    def launch(operands, workspace, stream):
        x, w, y = operands
        scratch = workspace.view(offset, y.dtype, (count,))
        compiled(x.view(count), w.view(1), y.view(count), scratch, driver.CUstream(stream))

    return launch
