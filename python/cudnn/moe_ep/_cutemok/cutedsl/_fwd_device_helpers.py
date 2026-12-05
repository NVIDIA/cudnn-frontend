# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""Device helpers shared by the forward megakernels: peer address lookup, readiness-counter arrive
and wait, a counting block barrier, the task swizzle and an overflow-safe ceiling division."""

import cutlass.cute as cute
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


@cute.jit
def _peer_address(peer_table: cute.Tensor, peer_rank: Int32) -> Int64:
    """Peer base address by runtime rank, from the ep_size-long address table."""
    return Int64(peer_table[peer_rank])


@dsl_user_op
def _sync_threads_count(predicate: Int32, *, loc=None, ip=None) -> Int32:
    """``bar.red.popc.u32``: block-wide barrier that also returns the number of
    threads with a non-zero ``predicate`` (CUDA ``__syncthreads_count``)."""
    result = llvm.inline_asm(
        T.i32(),
        [Int32(predicate).ir_value(loc=loc, ip=ip)],
        "{\n.reg .pred p;\nsetp.ne.u32 p, $1, 0;\nbar.red.popc.u32 $0, 0, p;\n}",
        "=r,r,~{memory}",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return Int32(result)


@cute.jit
def _counter_arrive_gpu(
    counter: cute.Tensor,
    index: Int32,
    increment: Int32 = Int32(1),
) -> None:
    """Add ``increment`` arrivals to the monotonic counter ``counter[index]`` (release, GPU scope)."""

    cute.arch.atomic_add(
        counter.iterator + index,
        increment,
        sem="release",
        scope="gpu",
    )


__all__ = [
    "_peer_address",
    "_sync_threads_count",
    "_counter_arrive_gpu",
]


@cute.jit
def _counter_wait_gpu(
    counter: cute.Tensor,
    index: Int32,
    required: Int32,
) -> None:
    """Spin until the monotonic counter ``counter[index]`` reaches ``required`` (acquire loads, GPU scope)."""

    pointer = counter.iterator + index
    observed = Int32(0)
    while observed < required:
        observed = cute.arch.load(
            pointer,
            Int32,
            sem="acquire",
            scope="gpu",
        )


@cute.jit
def _ceil_div_i32(value: Int32, divisor: Int32) -> Int32:
    # Nonnegative runtime counts: avoid overflow in value + divisor - 1.
    return value // divisor + Int32(value % divisor != Int32(0))
