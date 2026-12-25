# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dense per-tensor FP8 delta and amax reset for D_V = 64, 128 or 512, and the dK / dV head-split fold."""

from typing import Optional

import cuda.bindings.driver as cuda_driver
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import arith
from cutlass.experimental import primitives as nvvm

from cudnn.frost.tile_dsl.pointwise import abs_max_tree, fp32_to_fp16
from cudnn.frost.tile_dsl.thd import thd_port_origin
from cudnn.sdpa.bwd.kernels.sm100._fp8_common import _fold_amax, _pack_fp8, _scale_pairs
from cutlass.base_dsl.typing import Pointer

THREADS = 128
ROWS_PER_CTA = 8
LANES_PER_ROW = 16
ELEMENTS_PER_LANE = 8
RN = cute.math.RoundingMode.NEAREST_EVEN
FP8 = cutlass.Float8E4M3FN


@cute.jit
def _scalar(tensor):
    return cutlass.Float32(cutlass.make_array_view(tensor)[0])


@cute.jit
def _reset(tensor: Optional[cute.Tensor]):
    if cutlass.const_expr(tensor is not None):
        (tensor.iterator.raw_ptr()).store(cutlass.Float32(0.0))


@cute.kernel
def dot_do_o_d192_fp8_kernel(
    o: cute.Tensor,
    do: cute.Tensor,
    delta: cute.Tensor,
    descale_o: cute.Tensor,
    descale_do: cute.Tensor,
    amax_dq: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    rows_per_cta: cutlass.Constexpr[int] = ROWS_PER_CTA,
    lanes_per_row: cutlass.Constexpr[int] = LANES_PER_ROW,
    elements_per_lane: cutlass.Constexpr[int] = ELEMENTS_PER_LANE,
    thd_meta: Optional[cute.Tensor] = None,
    thd_origins: Optional[cute.Tensor] = None,
    o_origin: cutlass.Constexpr[int] = -1,
    do_origin: cutlass.Constexpr[int] = -1,
):
    """``rows_per_cta`` rows per CTA, ``lanes_per_row`` lanes of ``elements_per_lane`` each: the true-unit O . dO row sums.

    Packed THD (``thd_meta`` bound): ``batch`` is the sequence, O / dO rows start at their ports' origins and delta is the
    compact ``[1, H, T]`` carrier; rows past the sequence are neither read nor written."""
    block, batch, head = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    if block == 0 and batch == 0 and head == 0 and tid == 0:
        _reset(amax_dq)
        _reset(amax_dk)
        _reset(amax_dv)
        _reset(amax_dp)
    row = cutlass.Int64(block) * rows_per_cta + cutlass.Int64(tid // lanes_per_row)
    lane = tid % lanes_per_row
    elements = elements_per_lane * o.shape[3] // 128
    column = cutlass.Int64(lane) * elements
    if cutlass.const_expr(thd_meta is None):
        valid = row < cutlass.Int64(o.shape[1])
        io_row = cutlass.Int64(arith.select(valid.ir_value(), row.ir_value(), cutlass.Int64(o.shape[1] - 1).ir_value()))
        o_offset = (
            cutlass.Int64(batch) * cutlass.Int64(o.stride[0]) + io_row * cutlass.Int64(o.stride[1]) + cutlass.Int64(head) * cutlass.Int64(o.stride[2]) + column
        )
        do_offset = (
            cutlass.Int64(batch) * cutlass.Int64(do.stride[0])
            + io_row * cutlass.Int64(do.stride[1])
            + cutlass.Int64(head) * cutlass.Int64(do.stride[2])
            + column
        )
        delta_offset = (
            cutlass.Int64(batch) * cutlass.Int64(delta.stride[0]) + cutlass.Int64(head) * cutlass.Int64(delta.stride[1]) + row * cutlass.Int64(delta.stride[2])
        )
        do_values = (do.iterator.raw_ptr() + do_offset).load(count=elements, alignment=min(elements, elements_per_lane))
        o_values = (o.iterator.raw_ptr() + o_offset).load(count=elements, alignment=min(elements, elements_per_lane))
    else:
        data = cutlass.make_array_view(thd_meta)
        n_batch = thd_origins.shape[1]
        start = cutlass.Int32(data[n_batch + batch])
        valid = row < cutlass.Int64(cutlass.Int32(data[n_batch + batch + 1]) - start)
        delta_offset = cutlass.Int64(head) * cutlass.Int64(delta.stride[1]) + (cutlass.Int64(start) + row) * cutlass.Int64(delta.stride[2])
        do_values = cutlass.Vector.from_elements(tuple(do.element_type(0.0) for _ in range(elements)), do.element_type)
        o_values = cutlass.Vector.from_elements(tuple(o.element_type(0.0) for _ in range(elements)), o.element_type)
        if valid:
            o_token = thd_port_origin(thd_origins, o_origin, batch, start) + row
            do_token = thd_port_origin(thd_origins, do_origin, batch, start) + row
            o_offset = o_token * cutlass.Int64(o.stride[1]) + cutlass.Int64(head) * cutlass.Int64(o.stride[2]) + column
            do_offset = do_token * cutlass.Int64(do.stride[1]) + cutlass.Int64(head) * cutlass.Int64(do.stride[2]) + column
            do_values = (do.iterator.raw_ptr() + do_offset).load(count=elements, alignment=min(elements, elements_per_lane))
            o_values = (o.iterator.raw_ptr() + o_offset).load(count=elements, alignment=min(elements, elements_per_lane))
    pairs = []
    for j in cutlass.range_constexpr(elements // 2):
        high = cute.math.mul(do_values[2 * j + 1].to(cutlass.Float32), o_values[2 * j + 1].to(cutlass.Float32), rounding=RN, ftz=True)
        pairs.append(cute.math.fma(do_values[2 * j].to(cutlass.Float32), o_values[2 * j].to(cutlass.Float32), high, rounding=RN, ftz=True))
    dot = cute.math.add(pairs[0], pairs[1], rounding=RN, ftz=True)
    for j in cutlass.range_constexpr(2, elements // 2):
        dot = cute.math.add(dot, pairs[j], rounding=RN, ftz=True)
    steps = lanes_per_row.bit_length() - 1
    for step in cutlass.range_constexpr(steps):
        peer = nvvm.shfl_sync(thread_mask=0xFFFFFFFF, val=dot, offset=1 << (steps - 1 - step), mask_and_clamp=0x1F, kind=nvvm.Shfl.BFLY)
        dot = cute.math.add(dot, peer, rounding=RN, ftz=True)
    dot = cute.math.mul(dot, _scalar(descale_o) * _scalar(descale_do), rounding=RN, ftz=True)
    dot = cutlass.Float32(arith.select(valid.ir_value(), dot.ir_value(), cutlass.Float32(0.0).ir_value()))
    if cutlass.const_expr(thd_meta is None):
        if lane == 0:
            (delta.iterator.raw_ptr() + delta_offset).store(dot)
    elif lane == 0 and valid:
        (delta.iterator.raw_ptr() + delta_offset).store(dot)


dot_do_o_d192_fp8_kernel.set_name_prefix("cudnn")


@cute.jit
def delta_d192_fp8_host(
    o: cute.Tensor,
    do: cute.Tensor,
    delta: cute.Tensor,
    descale_o: cute.Tensor,
    descale_do: cute.Tensor,
    amax_dq: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    stream: cuda_driver.CUstream,
    wide: cutlass.Constexpr[bool] = False,
):
    """One dense launch over delta's rounded rows (a multiple of 128); ``wide`` = 32 rows x 8 lanes x 16 elements per CTA."""
    if cutlass.const_expr(wide):
        dot_do_o_d192_fp8_kernel(o, do, delta, descale_o, descale_do, amax_dq, amax_dk, amax_dv, amax_dp, 32, 8, 16).launch(
            grid=(delta.shape[2] // 32, o.shape[0], o.shape[2]), block=(256, 1, 1), stream=stream
        )
    else:
        dot_do_o_d192_fp8_kernel(o, do, delta, descale_o, descale_do, amax_dq, amax_dk, amax_dv, amax_dp).launch(
            grid=(delta.shape[2] // ROWS_PER_CTA, o.shape[0], o.shape[2]), block=(THREADS, 1, 1), stream=stream
        )


@cute.jit
def delta_thd_host(
    o: cute.Tensor,
    do: cute.Tensor,
    delta: cute.Tensor,
    descale_o: cute.Tensor,
    descale_do: cute.Tensor,
    amax_dq: Optional[cute.Tensor],
    amax_dk: Optional[cute.Tensor],
    amax_dv: Optional[cute.Tensor],
    amax_dp: Optional[cute.Tensor],
    meta: cute.Tensor,
    origins: cute.Tensor,
    max_sq: cutlass.Int32,
    o_origin: cutlass.Constexpr[int],
    do_origin: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    """Packed THD delta over the Q envelope: grid (row blocks of ``max_sq``, sequence, head), the dense launch's row geometry."""
    geometry = (ROWS_PER_CTA, LANES_PER_ROW, ELEMENTS_PER_LANE)
    blocks = cute.math.max((max_sq + geometry[0] - 1) // geometry[0], cutlass.Int32(1))
    dot_do_o_d192_fp8_kernel(
        o,
        do,
        delta,
        descale_o,
        descale_do,
        amax_dq,
        amax_dk,
        amax_dv,
        amax_dp,
        *geometry,
        meta,
        origins,
        o_origin,
        do_origin,
    ).launch(grid=(blocks, origins.shape[1], o.shape[2]), block=(THREADS, 1, 1), stream=stream)


FOLD_ELEMENTS = 16
FOLD_THREADS = 32


@cute.kernel
def fold_split_fp8_kernel(
    part: cute.Tensor,
    out: cute.Tensor,
    factor_a: cute.Tensor,
    factor_b: cute.Tensor,
    out_scale: Optional[cute.Tensor],
    amax: Optional[cute.Tensor],
    splits: cutlass.Constexpr[int],
    lanes_per_row: cutlass.Constexpr[int],
    rows_per_cta: cutlass.Constexpr[int],
):
    """One dK or dV row slice from the dK / dV kernel's head-split partials: the ``splits`` fp32 planes summed in plane
    order, times ``factor_a * factor_b`` (the unsplit epilogue's descales), folded into ``amax``, then cast (times
    ``out_scale`` for E4M3). ``part`` is ``[batch * splits, rows, H_kv, D]``; ``out`` is ``[batch, S_kv, H_kv, D]``."""
    block, batch, head = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    row = cutlass.Int64(block) * rows_per_cta + cutlass.Int64(tid // lanes_per_row)
    column = cutlass.Int64(tid % lanes_per_row) * FOLD_ELEMENTS
    valid = row < cutlass.Int64(out.shape[1])
    acc = [cutlass.Float32(0.0) for _ in range(FOLD_ELEMENTS)]
    if valid:
        for s in cutlass.range_constexpr(splits):
            src = (
                (cutlass.Int64(batch) * splits + s) * cutlass.Int64(part.stride[0])
                + row * cutlass.Int64(part.stride[1])
                + cutlass.Int64(head) * cutlass.Int64(part.stride[2])
                + column
            )
            for q in cutlass.range_constexpr(FOLD_ELEMENTS // 4):
                x = (part.iterator.raw_ptr() + src + q * 4).load(count=4, alignment=16)
                for j in cutlass.range_constexpr(4):
                    acc[q * 4 + j] = cute.math.add(acc[q * 4 + j], x[j], rounding=RN, ftz=True)
    scaled = _scale_pairs(acc, _scalar(factor_a) * _scalar(factor_b))
    if cutlass.const_expr(amax is not None):
        _fold_amax(abs_max_tree(scaled), amax)
    if valid:
        dst = (
            cutlass.Int64(batch) * cutlass.Int64(out.stride[0])
            + row * cutlass.Int64(out.stride[1])
            + cutlass.Int64(head) * cutlass.Int64(out.stride[2])
            + column
        )
        base = cutlass.make_array_view(out).data_ptr() + dst
        if cutlass.const_expr(out.element_type == FP8):
            Pointer(base, dtype=cutlass.Int32).store(_pack_fp8(_scale_pairs(scaled, _scalar(out_scale))), alignment=16)
        else:
            words = [fp32_to_fp16(scaled[2 * i], scaled[2 * i + 1], dtype=out.element_type) for i in range(FOLD_ELEMENTS // 2)]
            for q in cutlass.range_constexpr(2):
                Pointer(base + q * 8, dtype=cutlass.Int32).store(cutlass.Vector.from_elements(tuple(words[q * 4 : q * 4 + 4]), cutlass.Int32), alignment=16)


fold_split_fp8_kernel.set_name_prefix("cudnn")


@cute.jit
def fold_split_fp8_host(
    part: cute.Tensor,
    out: cute.Tensor,
    factor_a: cute.Tensor,
    factor_b: cute.Tensor,
    out_scale: Optional[cute.Tensor],
    amax: Optional[cute.Tensor],
    splits: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
):
    """One fold launch over the output rows; rows must be 16-byte aligned (D a multiple of 16). One warp per CTA: a
    B = 1, H_kv = 1 fold is a few thousand rows, which larger CTAs spread over too few SMs."""
    lanes = out.shape[3] // FOLD_ELEMENTS
    rows = FOLD_THREADS // lanes
    fold_split_fp8_kernel(part, out, factor_a, factor_b, out_scale, amax, splits, lanes, rows).launch(
        grid=((out.shape[1] + rows - 1) // rows, out.shape[0], out.shape[2]), block=(FOLD_THREADS, 1, 1), stream=stream
    )
