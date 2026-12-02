# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLU branch layout contracts and zero-copy CuTe views.

These views change addresses, not storage. ``gate_then_up`` is the persistent
parameter/checkpoint layout; ``interleaved_32`` is the existing MMA/epilogue order.
"""

import cutlass
import cutlass.cute as cute


GLU_LAYOUTS = ("interleaved_32", "gate_then_up")


def validate_glu_layout(glu_layout: str) -> str:
    if glu_layout not in GLU_LAYOUTS:
        raise ValueError(f"glu_layout must be one of {GLU_LAYOUTS}, got {glu_layout!r}")
    return glu_layout


@cute.jit
def interleaved_glu_view(tensor: cute.Tensor, axis: cutlass.Constexpr, block_size: cutlass.Constexpr = 32):
    """View a flat canonical branch axis in paired ``block_size`` chunks.

    Logical ``r + block_size*p + 2*block_size*q`` addresses canonical
    ``r + (N/2)*p + block_size*q``. The caller validates N divisibility.
    """
    extent = tensor.shape[axis]
    stride = tensor.stride[axis]
    shape = tuple((block_size, 2, extent // (2 * block_size)) if i == axis else tensor.shape[i] for i in range(cute.rank(tensor)))
    strides = tuple((stride, (extent // 2) * stride, block_size * stride) if i == axis else tensor.stride[i] for i in range(cute.rank(tensor)))
    return cute.make_tensor(tensor.iterator, cute.make_layout(shape, stride=strides))


@cute.jit
def paired_glu_sfb_view(tensor: cute.Tensor):
    """Pair whole canonical F8_128x4 scale atoms for one 256-column tile.

    The matching B view pairs 128 gate rows with 128 up rows, so these
    atoms can be consumed directly by the MMA without a SMEM permutation.
    Their internal F8_128x4 swizzle and 16-byte contiguous pieces are unchanged.
    """
    rest_n = tensor.shape[0][1]
    rest_stride = tensor.stride[0][1]
    return cute.make_tensor(
        tensor.iterator,
        cute.make_layout(
            ((tensor.shape[0][0], (2, rest_n // 2)), tensor.shape[1], tensor.shape[2]),
            stride=((tensor.stride[0][0], ((rest_n // 2) * rest_stride, rest_stride)), tensor.stride[1], tensor.stride[2]),
        ),
    )
