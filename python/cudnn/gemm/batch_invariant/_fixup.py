# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team.
# SPDX-License-Identifier: Apache-2.0
#
# Adapted from flashinfer/gemm/batch_invariant/fixup.py.

"""Fold workspace partials in increasing chunk order and apply the graph's epilogue."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32
from cutlass.cute.math import RoundingMode

_THREADS = 256
# When M is smaller than the grid limit, every block visits just one row.
# A fixed stride avoids a runtime division in both the cast and the fold.
ROW_STRIDE = 65535


@cute.jit
def reduce_partials(chunks: cutlass.Constexpr, partials, out, scale_a, scale_b, bias, stream, vec: cutlass.Constexpr = 4, pdl: cutlass.Constexpr = False):
    m, n, _ = out.shape
    grid = ((n - 1) // (_THREADS * vec) + 1, cutlass.min(m, Int32(ROW_STRIDE)), 1)
    _fold(chunks, partials, out, scale_a, scale_b, bias, vec, pdl).launch(grid=grid, block=(_THREADS, 1, 1), stream=stream, use_pdl=pdl)


@cute.kernel
def _fold(chunks: cutlass.Constexpr, partials, out, scale_a, scale_b, bias, vec: cutlass.Constexpr, pdl: cutlass.Constexpr):
    bx, by, _ = cute.arch.block_idx()
    col0 = (bx * _THREADS + cute.arch.thread_idx()[0]) * vec
    m, n, _ = out.shape
    if cutlass.const_expr(pdl):
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()  # a dependent waits for the folded output before reading it
    scale = None
    if cutlass.const_expr(scale_a is not None):
        scale = scale_a[0]
        if cutlass.const_expr(scale_b is not None):
            scale = cute.math.mul(scale, scale_b[0], rounding=RoundingMode.NEAREST_EVEN)
    # Every supported output row contains a multiple of eight elements.
    if col0 < n:
        for i in cutlass.range((m - 1 - by) // ROW_STRIDE + 1, unroll=1):
            row = by + i * ROW_STRIDE
            for j in cutlass.range_constexpr(vec):
                col = col0 + j
                acc = Float32(0)
                for chunk in cutlass.range_constexpr(chunks):
                    acc = cute.math.add(acc, partials[row, col, chunk], rounding=RoundingMode.NEAREST_EVEN)
                if cutlass.const_expr(scale is not None):
                    acc = cute.math.mul(acc, scale, rounding=RoundingMode.NEAREST_EVEN)
                if cutlass.const_expr(bias is not None):
                    acc = cute.math.add(acc, bias[col].to(Float32), rounding=RoundingMode.NEAREST_EVEN)
                out[row, col, 0] = acc.to(out.element_type)


_fold.set_name_prefix("cudnn")
