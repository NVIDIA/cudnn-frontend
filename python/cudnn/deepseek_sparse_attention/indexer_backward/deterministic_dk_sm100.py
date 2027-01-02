# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fixed-owner deterministic indexer dK accumulation for SM90 and SM100."""

from __future__ import annotations

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32

from cudnn.deepseek_sparse_attention.utils.compiler import compile_options
from cudnn.deepseek_sparse_attention.utils.runtime import resolve_stream
from cudnn.deepseek_sparse_attention.utils.tensor_conversion import fake_cute_tensor

from ._policy import (
    DEFAULT_DK_PLANES,
    INDEXER_BACKWARD_SM100_CAPABILITIES,
    NUM_DK_PLANES,
    NUM_DK_PRODUCER_CTAS,
    SUPPORTED_DK_PLANES,
    deterministic_dk_planes_bytes,
    deterministic_dk_producer_ctas,
    deterministic_dk_workspace_bytes,
    validate_deterministic_dk_plane_policy,
    validate_deterministic_dk_planes,
)

_compile_cache: dict = {}


class DeterministicDkReduceSm100:
    """Fold producer-private FP32 planes in numeric CTA order.

    The reducer uses only architecture-neutral scalar loads/adds/stores; the
    historical class name remains for downstream import compatibility.
    """

    def __init__(self, head_dim: int, num_planes: int):
        """Specialize the reducer for the contiguous dK row width."""
        self.head_dim = head_dim
        self.num_planes = validate_deterministic_dk_planes(num_planes)

    @cute.jit
    def __call__(
        self,
        mdK_planes: cute.Tensor,
        mdK: cute.Tensor,
        stream: cuda.CUstream,
    ):
        """Launch one fixed-order reduction block per flattened KV row."""
        # Both tensors are contiguous. Keep the plane-major scratch layout so
        # producer CTA i and reducer operand i address the same plane.
        seqlen_k = cute.size(mdK.shape[0]) * cute.size(mdK.shape[1])
        planes = cute.make_tensor(
            mdK_planes.iterator,
            cute.make_layout(
                (self.head_dim, seqlen_k * self.num_planes),
                stride=(1, cutlass.Int64(self.head_dim)),
            ),
        )
        out = cute.make_tensor(
            mdK.iterator,
            cute.make_layout(
                (self.head_dim, seqlen_k),
                stride=(1, cutlass.Int64(self.head_dim)),
            ),
        )
        self.store_output(planes, out, seqlen_k).launch(
            grid=(seqlen_k, 1, 1),
            block=(self.head_dim, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def store_output(self, mdK_planes: cute.Tensor, mdK: cute.Tensor, seqlen_k: Int32):
        """Fold the planes in fixed order and convert once to the output dtype."""
        row_idx, _, _ = cute.arch.block_idx()
        dim_idx, _, _ = cute.arch.thread_idx()
        if row_idx < seqlen_k and dim_idx < self.head_dim:
            acc = Float32(0.0)
            for plane_idx in cutlass.range(self.num_planes, unroll_full=True):
                acc += mdK_planes[dim_idx, row_idx + plane_idx * seqlen_k]
            mdK[dim_idx, row_idx] = mdK.element_type(acc)


_TORCH_TO_CUTLASS_OUTPUT_DTYPE = {torch.bfloat16: cutlass.BFloat16, torch.float32: cutlass.Float32}


def compile_reduce_deterministic_dk(head_dim: int, d_index_k_dtype: torch.dtype, num_planes: int):
    """Compile (or reuse) the plane reduction for the current device, from fake operands (R11)."""
    num_planes = validate_deterministic_dk_planes(num_planes)
    key = (torch.cuda.current_device(), head_dim, d_index_k_dtype, num_planes)
    fn = _compile_cache.get(key)
    if fn is None:
        kernel = DeterministicDkReduceSm100(head_dim, num_planes)
        fn = cute.compile(
            kernel,
            fake_cute_tensor(cutlass.Float32, 3),
            fake_cute_tensor(_TORCH_TO_CUTLASS_OUTPUT_DTYPE[d_index_k_dtype], 3),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=False),
            options=compile_options("--opt-level 2"),
        )
        _compile_cache[key] = fn
    return fn


def reduce_deterministic_dk(
    d_index_k_planes: torch.Tensor,
    d_index_k: torch.Tensor,
    num_planes: int,
    current_stream=None,
) -> None:
    """Reduce caller-owned planes into ``d_index_k`` without allocation."""
    num_planes = validate_deterministic_dk_planes(num_planes)
    if d_index_k_planes.shape[0] != num_planes:
        raise ValueError(f"d_index_k_planes has {d_index_k_planes.shape[0]} planes, expected {num_planes}")
    stream = resolve_stream(current_stream, device=d_index_k.device)
    with torch.cuda.device(d_index_k.device):
        fn = compile_reduce_deterministic_dk(d_index_k.shape[-1], d_index_k.dtype, num_planes)
        fn(d_index_k_planes, d_index_k, stream)
