# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Ordered BF16 rounding for batch-invariant single-projection experts."""

from typing import Optional

import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32

from .activation import PackedF32


@cute.jit
def bf16_pointwise(acc: cute.Tensor, tanh_clamp_scale: Optional[float]):
    """Return BF16 preactivation and the BF16 squared ReLU widened for FP32 score weighting."""
    z = cute.make_rmem_tensor(acc.shape, BFloat16)
    z.store(acc.load().to(BFloat16))
    q = cute.make_rmem_tensor(acc.shape, Float32)
    for i in cutlass.range_constexpr(0, cute.size(z), 2):
        x0, x1 = Float32(z[i]), Float32(z[i + 1])
        if cutlass.const_expr(tanh_clamp_scale is not None):
            s = Float32(tanh_clamp_scale)
            # Soft clamp precedes ReLU and has its own BF16 rounding boundary.
            x0 = Float32((s * cute.math.tanh(x0 / s, fastmath=False)).to(BFloat16))
            x1 = Float32((s * cute.math.tanh(x1 / s, fastmath=False)).to(BFloat16))
        positive = PackedF32.fmax((x0, x1), (Float32(0.0), Float32(0.0)))
        squared = PackedF32.mul(positive, positive)
        q[i] = Float32(squared[0].to(BFloat16))
        q[i + 1] = Float32(squared[1].to(BFloat16))
    return z, q
