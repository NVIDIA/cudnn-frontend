# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Static tensor contract for the BF16 input dispatch shared by W4A16 and W8A16."""

import cutlass
import cutlass.cute as cute

# Include the workspace and alignment contract in cache keys and exported symbols.
A16_ABI_VERSION = 2


def validate_a16_tensor(name, tensor, dtype, shape, stride, *, alignment=1):
    """Check the physical layout before raw-address loads and stores are traced."""
    if tensor.element_type is not dtype:
        raise TypeError(f"{name} must have dtype {dtype}.")
    if not cute.is_static(tensor.shape) or tensor.shape != shape:
        raise ValueError(f"{name} must have static shape {shape}.")
    if not cute.is_static(tensor.stride) or any(
        actual != expected and extent > 1 for actual, expected, extent in zip(tensor.stride, stride, shape)
    ):
        raise ValueError(f"{name} must have stride {stride}.")
    if alignment > 1 and tensor.iterator.alignment % alignment:
        raise ValueError(f"{name} must be aligned to {alignment} bytes.")


def validate_a16_dispatch(kernel, activation, topk_idx, topk_weights):
    # Dispatch publishes slots with the input token extent as its rank stride.
    # Receivers and the final reduction use the configured capacity instead.
    # A short batch must therefore retain the full buffers and pad IDs with -1.
    t, h, k = kernel.max_tokens_per_rank, kernel.hidden, kernel.num_topk
    validate_a16_tensor("activation", activation, cutlass.BFloat16, (t, h), (h, 1), alignment=16)
    validate_a16_tensor("topk_idx", topk_idx, cutlass.Int64, (t, k), (k, 1))
    validate_a16_tensor("topk_weights", topk_weights, cutlass.Float32, (t, k), (k, 1))
