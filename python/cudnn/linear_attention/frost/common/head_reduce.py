# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Grouped-head gradient reduction (GVA/GQA) for linear-attention backward.

With grouped heads a backward kernel that emits per-output-head gradients at
``HO`` heads leaves the true per-native-head gradient as the sum over each
head's group of ``r = HO // H`` consecutive output heads:

    out[t, i, ...] = sum_{j < r} in[t, i * r + j, ...]

Flat 1-D grid over output words: each thread owns one 16-byte chunk of an
f16/bf16 row (one 4-byte word of an fp32 fold, or of a row that is not whole
chunks), gathers it from all ``r`` group heads (coalesced, strided by
``inner_words``), accumulates in fp32, and stores it back.  Head count and
group size are runtime values.
Serves the f16/bf16 ``[total, HO, D]`` tensor grads (dQ/dK for GVA, dK/dV for
GQA) and the fp32 ``[total, HO]`` Gate/Beta grads.
"""

import cutlass
import cutlass.cute as cute
import cuda.bindings.driver as cuda

from cudnn.frost.tile_dsl.pointwise import f16x2_to_f32, fadd2, fp32_to_fp16
from cudnn.frost.tile_dsl.barrier import wait_on_dependent_grids
from cudnn.frost.tile_dsl.tma import ld_global_v4, st_global_v4
from cudnn.frost.pdl import graph_pdl_default

USE_PDL = graph_pdl_default()

BLOCK = 1024  # 4-byte words per CTA
ROW_CHUNKS = 16  # 16-byte chunks of a 128-element 16-bit row


@cute.kernel
def frost_head_reduce(
    mIn: cute.Tensor,
    mOut: cute.Tensor,
    total_words: cutlass.Int64,
    out_row_words: cutlass.Int64,
    out_head_words: cutlass.Int64,
    h_count: cute.FastDivmodDivisorV2,
    r: cutlass.Int32,
    inner_words: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    tidx, _, _ = cute.arch.thread_idx()
    bidx = cute.arch.block_idx()[0]
    thread_words = cutlass.const_expr(4 if io_dtype != cutlass.Float32 and inner_words % 4 == 0 else 1)
    gw = cutlass.Int64(cutlass.Int32(bidx)) * cutlass.Int64(BLOCK) + cutlass.Int64(cutlass.Int32(tidx)) * cutlass.Int64(thread_words)
    if gw < total_words:
        seg = gw // cutlass.Int64(inner_words)
        w_off = gw - seg * cutlass.Int64(inner_words)
        base = seg * (cutlass.Int64(r) * cutlass.Int64(inner_words)) + w_off
        t_idx, h_idx = divmod(seg.to(cutlass.Int32), h_count)
        out_off = cutlass.Int64(t_idx) * out_row_words + cutlass.Int64(h_idx) * out_head_words + w_off
        if cutlass.const_expr(io_dtype == cutlass.Float32):
            in_p = cute.recast_ptr(mIn.iterator, dtype=cutlass.Float32)
            out_p = cute.recast_ptr(mOut.iterator, dtype=cutlass.Float32)
            acc = cutlass.Float32(0.0)
            addr = base
            for i in cutlass.range(r):
                v = (in_p + addr).load()
                acc = v if i == 0 else acc + v
                addr = addr + cutlass.Int64(inner_words)
            (out_p + out_off).store(acc)
        elif cutlass.const_expr(thread_words == 4):
            out_row = cute.recast_ptr(mOut.iterator, dtype=cutlass.Int32) + out_off
            addr = mIn.iterator.toint() + base * cutlass.Int64(4)
            acc = [cutlass.Float32(0.0)] * 8
            for part in cutlass.range((r + cutlass.Int32(3)) // cutlass.Int32(4)):
                loads = [list(ld_global_v4(addr, cutlass.Int32))]
                for j in cutlass.range_constexpr(1, 4):
                    words = [cutlass.Int32(0)] * 4
                    if part * cutlass.Int32(4) + cutlass.Int32(j) < r:
                        words = list(ld_global_v4(addr + cutlass.Int64(j * inner_words * 4), cutlass.Int32))
                    loads.append(words)
                for j in cutlass.range_constexpr(4):
                    summed = []
                    for m in cutlass.range_constexpr(4):
                        lo, hi = f16x2_to_f32(loads[j][m], dtype=io_dtype)
                        summed.append(acc[2 * m] + lo)
                        summed.append(acc[2 * m + 1] + hi)
                    acc = summed
                addr = addr + cutlass.Int64(16 * inner_words)
            for m in cutlass.range_constexpr(4):
                (out_row + m).store(fp32_to_fp16(acc[2 * m], acc[2 * m + 1], dtype=io_dtype))
        else:
            in_p = cute.recast_ptr(mIn.iterator, dtype=cutlass.Int32)
            out_p = cute.recast_ptr(mOut.iterator, dtype=cutlass.Int32)
            acc_lo = cutlass.Float32(0.0)
            acc_hi = cutlass.Float32(0.0)
            addr = base
            for i in cutlass.range(r):
                lo, hi = f16x2_to_f32((in_p + addr).load(), dtype=io_dtype)
                acc_lo = lo if i == 0 else acc_lo + lo
                acc_hi = hi if i == 0 else acc_hi + hi
                addr = addr + cutlass.Int64(inner_words)
            (out_p + out_off).store(fp32_to_fp16(acc_lo, acc_hi, dtype=io_dtype))


@cute.jit
def launch(
    mIn: cute.Tensor,
    mOut: cute.Tensor,
    total_words: cutlass.Int64,
    out_row_words: cutlass.Int64,
    out_head_words: cutlass.Int64,
    grid_x: cutlass.Int32,
    h_count: cutlass.Int32,
    r: cutlass.Int32,
    inner_words: cutlass.Constexpr[int],
    io_dtype: cutlass.Constexpr,
    stream: cuda.CUstream,
) -> None:
    frost_head_reduce(mIn, mOut, total_words, out_row_words, out_head_words, cute.FastDivmodDivisorV2(h_count), r, inner_words, io_dtype).launch(
        grid=(grid_x, 1, 1),
        block=(BLOCK // (4 if io_dtype != cutlass.Float32 and inner_words % 4 == 0 else 1), 1, 1),
        stream=stream,
        use_pdl=USE_PDL,
    )


frost_head_reduce.set_name_prefix("cudnn", remove_cutlass_symbol=False)


# ADAPT https://gitlab-master.nvidia.com/gkwasniewski/adapt
@cute.kernel
def fold_both_heads(mDq, mDk, mDqOut, mDkOut, threads: cutlass.Constexpr[int]):
    if cutlass.const_expr(USE_PDL):
        wait_on_dependent_grids()
    block, _, _ = cute.arch.block_idx()
    thread, _, _ = cute.arch.thread_idx()
    index = cutlass.Int64(block // 2) * threads + thread
    segment = index // 16
    word = index % 16
    token = segment // 8
    head = segment % 8
    in_pointer = mDq.iterator.toint()
    out_pointer = mDqOut.iterator.toint()
    stride_t = cutlass.Int64(mDqOut.stride[0]) * 2
    stride_h = cutlass.Int64(mDqOut.stride[1]) * 2
    if block % 2 == 1:
        in_pointer = mDk.iterator.toint()
        out_pointer = mDkOut.iterator.toint()
        stride_t = cutlass.Int64(mDkOut.stride[0]) * 2
        stride_h = cutlass.Int64(mDkOut.stride[1]) * 2
    if token < mDqOut.shape[0]:
        source = in_pointer + segment * cutlass.Int64(8 * 256) + word * cutlass.Int64(16)
        accumulated = [cutlass.Float32(0.0)] * 8
        for part in cutlass.range_constexpr(2):
            burst = [ld_global_v4(source + cutlass.Int64((part * 4 + h) * 256), cutlass.Int32) for h in range(4)]
            for h in cutlass.range_constexpr(4):
                combined = []
                for i in cutlass.range_constexpr(4):
                    lo, hi = f16x2_to_f32(burst[h][i], dtype=cutlass.BFloat16)
                    a, b = fadd2(accumulated[2 * i], accumulated[2 * i + 1], lo, hi)
                    combined += [a, b]
                accumulated = combined
        output = out_pointer + token * stride_t + head * stride_h + word * cutlass.Int64(16)
        packed = [fp32_to_fp16(accumulated[2 * i], accumulated[2 * i + 1], dtype=cutlass.BFloat16) for i in range(4)]
        st_global_v4(output, packed, cutlass.Int32)


@cute.jit
def launch_fused(mDq, mDk, mDqOut, mDkOut, threads: cutlass.Constexpr[int], stream):
    blocks = cute.ceil_div(mDqOut.shape[0] * 8 * 16, threads)
    fold_both_heads(mDq, mDk, mDqOut, mDkOut, threads).launch(grid=(2 * blocks, 1, 1), block=(threads, 1, 1), stream=stream, use_pdl=USE_PDL)


@cute.jit
def _launch_mamba2_gradient(src, dst, d_k: cutlass.Constexpr[int], io_dtype: cutlass.Constexpr, stream):
    if cutlass.const_expr(dst is not None):
        words = cutlass.Int64(dst.shape[0]) * cutlass.Int64(dst.shape[1]) * cutlass.Int64(d_k // 2)
        launch(
            src,
            dst,
            words,
            cutlass.Int64(dst.stride[0]) // cutlass.Int64(2),
            cutlass.Int64(dst.stride[1]) // cutlass.Int64(2),
            cutlass.Int32((words + cutlass.Int64(BLOCK - 1)) // cutlass.Int64(BLOCK)),
            cutlass.Int32(dst.shape[1]),
            cutlass.Int32(src.shape[1]) // cutlass.Int32(dst.shape[1]),
            d_k // 2,
            io_dtype,
            stream,
        )


@cute.jit
def launch_mamba2_pair(dq_src, dq, dk_src, dk, d_k: cutlass.Constexpr[int], io_dtype: cutlass.Constexpr, stream):
    paired = cutlass.Boolean(False)
    if cutlass.const_expr(dq is not None and dk is not None and d_k == 128 and io_dtype == cutlass.BFloat16):
        q_start, k_start = dq.iterator.toint(), dk.iterator.toint()
        q_end = q_start + 2 * ((dq.shape[0] - 1) * cutlass.Int64(dq.stride[0]) + (dq.shape[1] - 1) * cutlass.Int64(dq.stride[1]) + d_k)
        k_end = k_start + 2 * ((dk.shape[0] - 1) * cutlass.Int64(dk.stride[0]) + (dk.shape[1] - 1) * cutlass.Int64(dk.stride[1]) + d_k)
        # The independent reductions can share a grid only when their stores are disjoint.
        paired = (
            (dq.shape[0] == 8192)
            & (dk.shape[0] == 8192)
            & (dq.shape[1] == 8)
            & (dk.shape[1] == 8)
            & (dq_src.shape[1] == 64)
            & (dk_src.shape[1] == 64)
            & (dq_src.stride[0] == 8192)
            & (dk_src.stride[0] == 8192)
            & (dq_src.stride[1] == 128)
            & (dk_src.stride[1] == 128)
            & (dq.stride[0] % 8 == 0)
            & (dq.stride[1] % 8 == 0)
            & (dk.stride[0] % 8 == 0)
            & (dk.stride[1] % 8 == 0)
            & (q_start % 16 == 0)
            & (k_start % 16 == 0)
            & ((q_end <= k_start) | (k_end <= q_start))
        )
        if paired:
            launch_fused(dq_src, dk_src, dq, dk, 128, stream)
    if not paired:
        _launch_mamba2_gradient(dq_src, dq, d_k, io_dtype, stream)
        _launch_mamba2_gradient(dk_src, dk, d_k, io_dtype, stream)


fold_both_heads.set_name_prefix("cudnn", remove_cutlass_symbol=False)
