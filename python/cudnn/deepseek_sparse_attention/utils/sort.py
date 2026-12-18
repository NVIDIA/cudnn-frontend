# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""One-CTA shared-memory sort of a query's top-k rows for the deterministic dKV backward kernels."""

import cutlass
import cutlass.cute as cute
from cutlass import Int32, Uint32

from cudnn._cutlass_compat import SmemAllocator

# Sorts after every valid KV row; written back as -1.
SORT_SENTINEL = 0x7FFFFFFF


def sort_cap(topk: int) -> int:
    """Return the sort width: ``topk`` rounded up to a power of two."""
    return 1 << (int(topk) - 1).bit_length()


def sort_smem_bytes(topk: int, num_threads: int) -> int:
    """Return the dynamic shared memory ``sort_query_rows`` takes from the CTA's base."""
    return (4 * sort_cap(topk) + 15) // 16 * 16 + 4 * (num_threads // 32)


@cute.jit
def sort_query_rows(
    rows: cute.Tensor,
    topk: Int32,
    seqlen_kv: Int32,
    sorted_rows: cute.Tensor,
    tidx: Int32,
    cap: cutlass.Constexpr[int],
    num_threads: cutlass.Constexpr[int],
) -> cute.Tensor:
    """Write the valid rows among ``rows[:topk]`` to ``sorted_rows`` ascending, -1 after; every thread of the CTA calls this.

    ``cap`` is ``sort_cap`` of the top-k width. The sort keys live in dynamic shared memory from the CTA's base
    (``sort_smem_bytes``); the call returns them, sorted with ``SORT_SENTINEL`` after the valid rows. Keys that
    are already ascending skip the sort.
    """
    smem = SmemAllocator()
    keys = smem.allocate_tensor(Int32, cute.make_layout((cap,)), byte_alignment=16)
    warp_flags = smem.allocate_tensor(Int32, cute.make_layout((num_threads // 32,)), byte_alignment=16)
    for position in cutlass.range(tidx, cap, num_threads, unroll=1):
        key = Int32(SORT_SENTINEL)
        if position < topk:
            row = rows[position]
            if row >= Int32(0) and row < seqlen_kv:
                key = row
        keys[position] = key
    cute.arch.barrier()
    inversion = cutlass.Boolean(False)
    for position in cutlass.range(tidx + Int32(1), cap, num_threads, unroll=1):
        if keys[position - Int32(1)] > keys[position]:
            inversion = cutlass.Boolean(True)
    warp_inversions = Uint32(cute.arch.vote_ballot_sync(inversion))
    if tidx % Int32(32) == Int32(0):
        warp_flags[tidx // Int32(32)] = Int32(0)
        if warp_inversions != Uint32(0):
            warp_flags[tidx // Int32(32)] = Int32(1)
    cute.arch.barrier()
    any_unsorted = Int32(0)
    for warp in cutlass.range_constexpr(num_threads // 32):
        any_unsorted = any_unsorted | warp_flags[warp]
    if any_unsorted != Int32(0):
        bitonic_sort(keys, tidx, cap, num_threads)
    for position in cutlass.range(tidx, cute.size(sorted_rows), num_threads, unroll=1):
        key = keys[position]
        if key == Int32(SORT_SENTINEL):
            key = Int32(-1)
        sorted_rows[position] = key
    return keys


@cute.jit
def bitonic_sort(keys: cute.Tensor, tidx: Int32, cap: cutlass.Constexpr[int], num_threads: cutlass.Constexpr[int]):
    """Bitonic sort of ``cap`` (a power of two) shared-memory keys (one CTA)."""
    per = cap // num_threads
    stages = cap.bit_length()
    if cutlass.const_expr(per < 2):
        for size_log in cutlass.range_constexpr(1, stages):
            for stride_log in cutlass.range_constexpr(size_log - 1, -1, -1):
                stride = 1 << stride_log
                for pair in cutlass.range(tidx, cap // 2, num_threads, unroll=1):
                    low = (pair >> Int32(stride_log)) * Int32(2 * stride) + (pair & Int32(stride - 1))
                    high = low + Int32(stride)
                    a = keys[low]
                    b = keys[high]
                    if (low & Int32(1 << size_log)) == Int32(0):
                        if a > b:
                            keys[low] = b
                            keys[high] = a
                    else:
                        if a < b:
                            keys[low] = b
                            keys[high] = a
                cute.arch.barrier()
    else:
        vals = cute.make_rmem_tensor((per,), Int32)
        base = tidx * Int32(per)
        for e in cutlass.range_constexpr(per):
            vals[e] = keys[base + Int32(e)]
        for size_log in cutlass.range_constexpr(1, stages):
            size = 1 << size_log
            for stride_log in cutlass.range_constexpr(size_log - 1, -1, -1):
                stride = 1 << stride_log
                if cutlass.const_expr(stride < per):
                    for e in cutlass.range_constexpr(per):
                        if cutlass.const_expr((e & stride) == 0):
                            low = min(vals[e], vals[e + stride])
                            high = max(vals[e], vals[e + stride])
                            descending = (((base + Int32(e)) // Int32(size)) & Int32(1)) != Int32(0)
                            vals[e] = high if descending else low
                            vals[e + stride] = low if descending else high
                else:
                    take_low = (((tidx // Int32(stride // per)) ^ (tidx // Int32(size // per))) & Int32(1)) == Int32(0)
                    if cutlass.const_expr(stride < 32 * per):
                        for e in cutlass.range_constexpr(per):
                            other = cute.arch.shuffle_sync_bfly(vals[e], offset=stride // per)
                            vals[e] = min(vals[e], other) if take_low else max(vals[e], other)
                    else:
                        cute.arch.barrier()
                        for e in cutlass.range_constexpr(per):
                            keys[base + Int32(e)] = vals[e]
                        cute.arch.barrier()
                        for e in cutlass.range_constexpr(per):
                            other = keys[(base ^ Int32(stride)) + Int32(e)]
                            vals[e] = min(vals[e], other) if take_low else max(vals[e], other)
        cute.arch.barrier()
        for e in cutlass.range_constexpr(per):
            keys[base + Int32(e)] = vals[e]
        cute.arch.barrier()
