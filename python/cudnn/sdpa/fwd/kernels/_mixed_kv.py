# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native FP8 cache conversion into the half-input attention MMA layouts."""

import cutlass
import cutlass.cute as cute
from cudnn.frost.tile_dsl.swizzle import swizzle_xor
from cutlass.base_dsl.version_info import CUDA_VERSION
from cutlass.cute.arch.nvvm_wrappers import inline_ptx


def _packed_asm(src_dtype, out_dtype, *, global_src=False):
    src = "e4m3x2" if src_dtype == cutlass.Float8E4M3FN else "e5m2x2"
    dst = "bf16x2" if out_dtype == cutlass.BFloat16 else "f16x2"
    # Direct FP8 -> BF16 packed widening requires PTX 9.2 (CUDA 13.2).
    # Older DSL compilers and the global loader widen through FP16, which
    # represents every finite FP8 value exactly, including subnormals and signed zero.
    if out_dtype == cutlass.BFloat16 and (global_src or (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 2)):
        convert = (
            "{ .reg .b16 lo, hi; "
            + " ".join(
                f"cvt.rn.f16x2.{src} y{i}, p{i}; mov.b32 {{lo, hi}}, y{i}; " f"cvt.rn.bf16.f16 lo, lo; cvt.rn.bf16.f16 hi, hi; mov.b32 y{i}, {{lo, hi}};"
                for i in range(4)
            )
            + " }"
        )
    else:
        convert = " ".join(f"cvt.rn.{dst}.{src} y{i}, p{i};" for i in range(4))
    return (
        "{ .reg .b32 x0, x1, y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3; "
        + (
            ".reg .pred live; setp.ne.u32 live, $2, 0; mov.b32 x0, 0; mov.b32 x1, 0; @live ld.global.v2.b32 {x0, x1}, [$0]; "
            if global_src
            else "ld.shared.v2.b32 {x0, x1}, [$0]; "
        )
        + "mov.b32 {p0, p1}, x0; mov.b32 {p2, p3}, x1; "
        + convert
        + " st.shared.v4.b32 [$1], {y0, y1, y2, y3}; }"
    )


def _strided_asm(src_dtype, out_dtype, chunks: int, src_step: int, dst_step: int):
    """``chunks`` groups of eight elements at fixed byte steps from two base addresses ($0 source, $1 destination): every
    load first, then each group's widening and store. One asm block, because the compiler cannot hoist a shared load
    above an earlier shared store to a dynamic address, so group by group the loop would run at shared-memory latency.
    The steps are whole swizzle periods: each group's swizzled column is its lane's and the offsets are immediates."""
    src = "e4m3x2" if src_dtype == cutlass.Float8E4M3FN else "e5m2x2"
    dst = "bf16x2" if out_dtype == cutlass.BFloat16 else "f16x2"
    if out_dtype == cutlass.BFloat16 and (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 2):
        raise ValueError("strided FP8 widening needs the direct FP8 -> BF16 conversion (PTX 9.2, CUDA 13.2)")
    regs = ", ".join(f"x{i}" for i in range(2 * chunks))
    body = " ".join(f"ld.shared.v2.b32 {{x{2 * i}, x{2 * i + 1}}}, [$0+{i * src_step}];" for i in range(chunks))
    for i in range(chunks):
        body += f" mov.b32 {{p0, p1}}, x{2 * i}; mov.b32 {{p2, p3}}, x{2 * i + 1};"
        body += " " + " ".join(f"cvt.rn.{dst}.{src} y{j}, p{j};" for j in range(4))
        body += f" st.shared.v4.b32 [$1+{i * dst_step}], {{y0, y1, y2, y3}};"
    return "{ .reg .b32 " + regs + ", y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3; " + body + " }"


@cute.jit
def convert_fp8_smem_tile(
    src, dst, dst_swizzle: cutlass.Constexpr[int], out_dtype: cutlass.Constexpr, chunks: cutlass.Constexpr[int] = 0, part=0, parts: cutlass.Constexpr[int] = 1
):
    """Convert one byte-TMA tile to its corresponding half MMA SMEM layout.

    The source and destination have identical logical subtiles, with one and
    two bytes per element respectively. TMA swizzles therefore differ by a
    factor of two; reusing the raw offset would permute rows silently. Every
    finite E4M3/E5M2 value is exactly representable in either half type.
    Each lane widens eight contiguous values with four packed conversions,
    one 64-bit load and one 128-bit store. Eight elements stay within both
    swizzles' 16-byte chunks, so the vector preserves the logical permutation.
    ``chunks > 0`` selects the strided form: each lane widens ``chunks`` groups
    spaced ``elems_per_stage / chunks`` apart in one asm block, and ``parts`` warps
    split the slab (warp ``part`` takes every ``parts``-th 256-element row of groups).
    Called by all 32 lanes of each converting warp after TMA completion.
    The caller owns publication to the async consumer and the raw-slab reuse barrier.
    """
    width = cutlass.const_expr(dst.tma_granu_elems)
    if cutlass.const_expr(width * 2 != dst_swizzle):
        raise ValueError("mixed FP8 KV: destination swizzle must match the half-width TMA subtile")
    rows = cutlass.const_expr(dst.tma_subtile_stride_elems // width)
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    if cutlass.const_expr(chunks > 0):
        # Group u of a lane sits elems_per_stage / chunks elements after group u - 1, a whole number of 8-row swizzle
        # periods, so one base address per row of groups and immediate offsets reach every group.
        step = cutlass.const_expr(dst.elems_per_stage // chunks)
        if cutlass.const_expr(dst.elems_per_stage % chunks != 0 or step % (8 * width) != 0):
            raise ValueError("mixed FP8 KV: strided conversion needs a step of whole 8-row swizzle periods")
        if cutlass.const_expr((step // 256) % parts != 0):
            raise ValueError("mixed FP8 KV: the strided conversion's groups must split evenly over the converter warps")
        for base in cutlass.range(part * 256, step, 256 * parts, unroll=1):
            logical = base + lane * cutlass.Int32(8)
            col = logical % cutlass.Int32(width)
            row = (logical // cutlass.Int32(width)) % cutlass.Int32(rows)
            outer = (logical // cutlass.Int32(width * rows)) * cutlass.Int32(width * rows)
            s_ptr = src.base.subview(outer + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 1)).data_ptr()
            d_ptr = dst.base.subview(outer + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 2)).data_ptr()
            inline_ptx(_strided_asm(src.base.dtype, out_dtype, chunks, step, 2 * step), read_only_args=[s_ptr, d_ptr])
        return
    if cutlass.const_expr(parts != 1):
        raise ValueError("mixed FP8 KV: only the strided conversion splits over warps")
    # Eight chunks amortize loop/index work while preserving the warp-owned stores.
    for base in cutlass.range(0, dst.elems_per_stage, 256, unroll=8):
        logical = base + lane * cutlass.Int32(8)
        col = logical % cutlass.Int32(width)
        row = (logical // cutlass.Int32(width)) % cutlass.Int32(rows)
        outer = (logical // cutlass.Int32(width * rows)) * cutlass.Int32(width * rows)
        src_idx = outer + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 1)
        dst_idx = outer + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 2)
        inline_ptx(
            _packed_asm(src.base.dtype, out_dtype),
            read_only_args=[src.base.subview(src_idx).data_ptr(), dst.base.subview(dst_idx).data_ptr()],
        )


def _nvfp4_strided_asm(out_dtype, chunks: int, raw_steps, sf_steps, dst_step: int):
    """``chunks`` groups of eight E2M1 values ($0 raw bytes, $1 E4M3 block scales, $2 half destination): every raw and
    scale load first, then each group's widening and store. Group ``u`` reads its four raw bytes at ``raw_steps[u]``, its
    scale byte at ``sf_steps[u]`` and stores eight halves at ``u * dst_step``.

    Both widenings are exact and so is the product: an E2M1 value has two significant bits and an E4M3 scale four, and
    every product lies inside FP16's normal range, so ``mul.rn.f16x2`` does not round. The BF16 operand narrows the
    FP16 product, which BF16 also represents exactly."""
    bf16 = out_dtype == cutlass.BFloat16
    regs = ", ".join(f"x{i}" for i in range(chunks))
    scales = ", ".join(f"s{i}" for i in range(chunks))
    body = " ".join(f"ld.shared.b32 x{u}, [$0+{raw_steps[u]}];" for u in range(chunks))
    body += " " + " ".join(f"ld.shared.u8 s{u}, [$1+{sf_steps[u]}];" for u in range(chunks))
    for u in range(chunks):
        # Both bytes of the 16-bit operand carry the scale: one packed widening gives the scale in both FP16 halves.
        body += f" mul.lo.u16 s{u}, s{u}, 257; cvt.rn.f16x2.e4m3x2 c, s{u};"
        body += f" mov.b32 {{q0, q1, q2, q3}}, x{u};"
        for j in range(4):
            body += f" cvt.rn.f16x2.e2m1x2 y{j}, q{j}; mul.rn.f16x2 y{j}, y{j}, c;"
            if bf16:
                body += f" mov.b32 {{lo, hi}}, y{j}; cvt.rn.bf16.f16 lo, lo; cvt.rn.bf16.f16 hi, hi; mov.b32 y{j}, {{lo, hi}};"
        body += f" st.shared.v4.b32 [$2+{u * dst_step}], {{y0, y1, y2, y3}};"
    return "{ .reg .b32 " + regs + ", c, y0, y1, y2, y3; .reg .b16 " + scales + ", lo, hi; .reg .b8 q0, q1, q2, q3; " + body + " }"


@cute.jit
def convert_nvfp4_smem_tile(
    raw,
    sf,
    dst,
    dst_swizzle: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    head_dim: cutlass.Constexpr[int],
    chunks: cutlass.Constexpr[int],
    part,
    parts: cutlass.Constexpr[int],
    sf_swizzled: cutlass.Constexpr[bool] = False,
):
    """Widen one NVFP4 tile (two E2M1 per byte, one E4M3 scale per 16 values of a row) into its half MMA SMEM layout.

    ``raw`` is the unswizzled byte image of ``dst``'s TMA subtiles (byte ``logical // 2``, low nibble first); ``sf``
    holds the tile's scale rows, ``head_dim // 16`` bytes per key, keys in tile order. ``dst`` is a K or V stage: rows
    are keys, ``tma_granu_elems`` head-dim columns per subtile. Each lane widens ``chunks`` groups of eight values spaced
    ``elems_per_stage / chunks`` apart, and ``parts`` warps split the slab as in :func:`convert_fp8_smem_tile`; eight
    values share one scale, since a group never crosses a 16-value block. ``sf_swizzled``: the scale rows are a paged
    cache's 4-token swizzle, whose groups of four keys start at a multiple of four in the tile (block ``b`` of key ``t`` at
    key ``(t // 4) * 4 + b // (n / 4)``, block ``(b % (n / 4)) * 4 + t % 4``, ``n = head_dim / 16``). Called by all 32 lanes
    of each converting warp after the raw and scale copies completed; the caller owns publication and the raw-slot reuse
    barrier.
    """
    width = cutlass.const_expr(dst.tma_granu_elems)
    if cutlass.const_expr(width * 2 != dst_swizzle):
        raise ValueError("NVFP4 KV: destination swizzle must match the half-width TMA subtile")
    rows = cutlass.const_expr(dst.tma_subtile_stride_elems // width)
    subtile = cutlass.const_expr(width * rows)
    step = cutlass.const_expr(dst.elems_per_stage // chunks)
    if cutlass.const_expr(dst.elems_per_stage % chunks != 0 or step % (8 * width) != 0 or subtile % step != 0):
        raise ValueError("NVFP4 KV: strided conversion needs a step of whole 8-row swizzle periods that divides a subtile")
    if cutlass.const_expr((step // 256) % parts != 0):
        raise ValueError("NVFP4 KV: the strided conversion's groups must split evenly over the converter warps")
    sf_row = cutlass.const_expr(head_dim // 16)
    per = cutlass.const_expr(sf_row // 4)
    if cutlass.const_expr(sf_swizzled and (sf_row % 4 != 0 or (step // width) % 4 != 0 or (width // 16) % per != 0)):
        raise ValueError("NVFP4 KV: the swizzled scales need d / 16 a multiple of 4 and group steps of whole 4-key groups")
    # A lane's first group lies in subtile 0 below row step / width, so group u sits whole rows (and subtiles) further:
    # its raw and scale offsets are constants. Under the swizzle a whole 4-key group further moves a scale by whole
    # rows, and a whole subtile by width / 16 / per rows of the group.
    raw_steps = cutlass.const_expr(tuple(u * step // 2 for u in range(chunks)))
    if cutlass.const_expr(sf_swizzled):
        sf_steps = cutlass.const_expr(tuple(((u * step % subtile) // width + (u * step // subtile) * (width // 16) // per) * sf_row for u in range(chunks)))
    else:
        sf_steps = cutlass.const_expr(tuple((u * step % subtile) // width * sf_row + (u * step // subtile) * (width // 16) for u in range(chunks)))
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    for base in cutlass.range(part * 256, step, 256 * parts, unroll=1):
        logical = base + lane * cutlass.Int32(8)
        col = logical % cutlass.Int32(width)
        row = logical // cutlass.Int32(width)
        r_ptr = raw.subview(logical // cutlass.Int32(2)).data_ptr()
        blk = col // cutlass.Int32(16)
        if cutlass.const_expr(sf_swizzled):
            sf_idx = ((row // cutlass.Int32(4)) * cutlass.Int32(4) + blk // cutlass.Int32(per)) * cutlass.Int32(sf_row)
            sf_idx = sf_idx + (blk % cutlass.Int32(per)) * cutlass.Int32(4) + row % cutlass.Int32(4)
        else:
            sf_idx = row * cutlass.Int32(sf_row) + blk
        f_ptr = sf.subview(sf_idx).data_ptr()
        d_ptr = dst.base.subview(row * cutlass.Int32(width) + swizzle_xor(row, col, width, 2)).data_ptr()
        inline_ptx(_nvfp4_strided_asm(out_dtype, chunks, raw_steps, sf_steps, 2 * step), read_only_args=[r_ptr, f_ptr, d_ptr])
