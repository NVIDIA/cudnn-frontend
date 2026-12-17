# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The rank fold: ``out[i] = round(((x_0[i] + x_1[i]) + ...) + x_{R-1}[i])`` over R contribution rows.

Row 0 is widened to FP32 exactly; each later row is added with an FP32 add rounded to nearest even that keeps
subnormals (``add.rn.f32``, no ``.ftz``); the sum is rounded to the row dtype once (to nearest even; none for FP32).
Rows lie ``pitch`` bytes apart. A thread folds ``vec`` consecutive elements, 16 bytes when ``vec > 1``; the vector width
changes which thread computes an element, never its arithmetic.

Importing this module requires the CuTe DSL; callers gate its version first (``python/cudnn/AGENTS.md`` Rule 7).
"""

from dataclasses import dataclass

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64
from cutlass.cute.math import RoundingMode

from cudnn._api import kernel_range
from cudnn._cutlass_compat import AddressSpace
from cudnn._device import device_info
from cudnn.frost.compiled_cache import compile_cached
from cudnn.frost.device import device_context

_THREADS = 256
_BLOCKS_PER_SM = 8
_DTYPES = {"bf16": BFloat16, "f16": Float16, "f32": Float32}


@cute.kernel
def _fold_ranks(src: Int64, pitch: Int64, ranks: Int32, out: Int64, nvec: Int32, dtype: cutlass.Constexpr, vec: cutlass.Constexpr):
    bx, _, _ = cute.arch.block_idx()
    gx, _, _ = cute.arch.grid_dim()
    step = vec * dtype.width // 8
    for i in cutlass.range(bx * _THREADS + cute.arch.thread_idx()[0], nvec, gx * _THREADS, unroll=1):
        offset = Int64(i) * step
        first = cute.make_tensor(cute.make_ptr(dtype, src + offset, AddressSpace.gmem, assumed_align=step), cute.make_layout((vec,)))
        acc = cute.make_rmem_tensor(cute.make_layout((vec,)), Float32)
        acc.store(first.load().to(Float32))
        for r in cutlass.range(1, ranks, unroll=4):
            row = cute.make_tensor(cute.make_ptr(dtype, src + Int64(r) * pitch + offset, AddressSpace.gmem, assumed_align=step), cute.make_layout((vec,)))
            x = cute.make_rmem_tensor(cute.make_layout((vec,)), Float32)
            x.store(row.load().to(Float32))
            for j in cutlass.range_constexpr(vec):
                acc[j] = cute.math.add(acc[j], x[j], rounding=RoundingMode.NEAREST_EVEN)
        dst = cute.make_tensor(cute.make_ptr(dtype, out + offset, AddressSpace.gmem, assumed_align=step), cute.make_layout((vec,)))
        dst.store(acc.load().to(dtype))


_fold_ranks.set_name_prefix("cudnn")


class _Fold:
    def __init__(self, dtype, vec):
        self.dtype = dtype
        self.vec = vec

    @cute.jit
    def __call__(self, src: Int64, pitch: Int64, ranks: Int32, out: Int64, nvec: Int32, blocks: Int32, stream: cuda.CUstream):
        _fold_ranks(src, pitch, ranks, out, nvec, self.dtype, self.vec).launch(grid=(blocks, 1, 1), block=(_THREADS, 1, 1), stream=stream)


@dataclass(frozen=True)
class Fold:
    launch: object
    vec: int
    max_blocks: int

    def __call__(self, src, pitch, ranks, out, count, stream):
        """Fold ``ranks`` rows of ``count`` elements at ``src`` into ``out``, on ``stream``."""
        nvec = count // self.vec
        blocks = max(1, min(-(-nvec // _THREADS), self.max_blocks))
        with kernel_range("batch_invariant_rank_fold"):
            self.launch(src, pitch, ranks, out, nvec, blocks, cuda.CUstream(stream))


def build(dtype, vec, device):
    """The fold for ``dtype`` (``bf16``, ``f16`` or ``f32``) and ``vec`` elements per thread, compiled for ``device``."""
    with device_context(device):
        launch = compile_cached(
            _Fold(_DTYPES[dtype], vec),
            Int64(0),
            Int64(0),
            Int32(0),
            Int64(0),
            Int32(0),
            Int32(0),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            cache_key=f"batch_invariant_rank_fold_v1_{dtype}_{vec}",
            symbol="batch_invariant_rank_fold",
            options="--enable-tvm-ffi",
        )
    return Fold(launch, vec, _BLOCKS_PER_SM * device_info(device).sm_count)
