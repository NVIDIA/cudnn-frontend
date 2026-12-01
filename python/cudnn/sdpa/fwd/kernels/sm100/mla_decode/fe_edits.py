# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FE-owned device helpers called at the vendored kernels' ``# FE edit`` points (PORTING.md).

(b) The FP8 graph's descales and output scale are device tensors: fold them into the kernel's two scalar scales.
(c) Amax_O is max |O| before ``scale_o`` over valid rows, reduced per warp and merged with an integer atomic max
(the float bit pattern orders like the value for non-negative floats).
"""

import cutlass
import cutlass.cute as cute
from cutlass.base_dsl.typing import Pointer
from cutlass.experimental import primitives as nvvm


@cute.jit
def device_scalar(t):
    return cutlass.Float32(cutlass.make_array_view(t)[0])


@cute.jit
def fold_scales(softmax_scale_log2, output_scale, descale_q, descale_k, descale_v, scale_o):
    s, o = softmax_scale_log2, output_scale
    if cutlass.const_expr(descale_q is not None):
        s = s * device_scalar(descale_q) * device_scalar(descale_k)
        o = o * device_scalar(descale_v) * device_scalar(scale_o)
    return s, o


@cute.jit
def inverse_scale(scale_o):
    value = cutlass.Float32(1.0)
    if cutlass.const_expr(scale_o is not None):
        value = cutlass.Float32(1.0) / device_scalar(scale_o)
    return value


@cute.jit
def reset_amax(amax):
    """Block (0, 0, 0) clears Amax_O; the reducer launch that follows on the stream is the only writer."""
    tx, ty, tz = cute.arch.thread_idx()
    bx, by, bz = cute.arch.block_idx()
    if (tx == 0) & (ty == 0) & (tz == 0) & (bx == 0) & (by == 0) & (bz == 0):
        amax.iterator.store(amax.element_type(0))


@cute.jit
def abs_max(frag, init):
    """max(init, |frag[i]|); NaN elements are dropped (fmax keeps the number)."""
    m = init
    for i in cutlass.range_constexpr(cute.size(frag)):
        m = cute.arch.fmax(m, cute.arch.fmax(frag[i], -frag[i]))
    return m


@cute.jit
def atomic_amax(amax, local):
    """Merge one non-negative per-thread value into Amax_O; every lane of the warp must call this."""
    m = cute.arch.warp_reduction_max(local)
    if cute.arch.lane_idx() == 0:
        nvvm.atomicrmw(nvvm.AtomicOp.MAX, Pointer(amax.iterator.raw_ptr(), dtype=cutlass.Int32), m.bitcast(cutlass.Int32))
