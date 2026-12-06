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


def _nvfp4_asm(out_dtype):
    """Eight e2m1 values (four bytes at $0, element 2i in the low nibble of byte i) times their block's e4m3 scale (the
    byte at $2) -> eight half values stored at $1. Each step is exact: e2m1 and e4m3 values are binary16 values, their
    product has at most six significant bits, and it lies in the half and bf16 ranges, so the final conversion moves bits.
    The chain is FlashInfer's (#9290, ``batch_invariant/blocks/convert.py``)."""
    pack = "cvt.rn.bf16x2.f32" if out_dtype == cutlass.BFloat16 else "cvt.rn.f16x2.f32"
    body = (
        "{ .reg .b32 x, h0, h1, h2, h3, sh, y0, y1, y2, y3; .reg .b8 b0, b1, b2, b3; "
        ".reg .b16 sb, sc, sx, a0, a1, a2, a3, a4, a5, a6, a7; .reg .f32 fs, f0, f1, f2, f3, f4, f5, f6, f7; "
        "ld.shared.b32 x, [$0]; ld.shared.u8 sb, [$2]; "
        "cvt.rn.f16x2.e4m3x2 sh, sb; mov.b32 {sc, sx}, sh; cvt.f32.f16 fs, sc; "
        "mov.b32 {b0, b1, b2, b3}, x; "
    )
    for i in range(4):
        body += f"cvt.rn.f16x2.e2m1x2 h{i}, b{i}; mov.b32 {{a{2 * i}, a{2 * i + 1}}}, h{i}; "
    for i in range(8):
        body += f"cvt.f32.f16 f{i}, a{i}; mul.rn.f32 f{i}, f{i}, fs; "
    for i in range(4):
        body += f"{pack} y{i}, f{2 * i + 1}, f{2 * i}; "
    return body + "st.shared.v4.b32 [$1], {y0, y1, y2, y3}; }"


@cute.jit
def convert_nvfp4_smem_tile(
    src,
    dst,
    sf,
    sf_row_elems: cutlass.Constexpr[int],
    dst_swizzle: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    part=0,
    parts: cutlass.Constexpr[int] = 1,
):
    """Widen one packed-FP4 byte-TMA tile into its half MMA SMEM layout, applying the E4M3 block scales.

    ``src`` holds the tile's bytes (two elements per byte) in the same logical subtiles as ``dst``, so its TMA swizzle is
    a quarter of the destination's. ``sf`` holds the stage's block scales, key-major: ``sf_row_elems`` (D / 16) bytes per
    key, key = the destination row. Each lane widens eight contiguous values (one 32-bit load, one 128-bit store), all in
    one 16-element block; ``parts`` warps split the slab (warp ``part`` takes every ``parts``-th 256-element group).
    Called by all 32 lanes of each converting warp after the raw tile and its scales are complete."""
    width = cutlass.const_expr(dst.tma_granu_elems)
    if cutlass.const_expr(width * 2 != dst_swizzle):
        raise ValueError("NVFP4 KV: destination swizzle must match the half-width TMA subtile")
    rows = cutlass.const_expr(dst.tma_subtile_stride_elems // width)
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    asm = cutlass.const_expr(_nvfp4_asm(out_dtype))
    for base in cutlass.range(part * 256, dst.elems_per_stage, 256 * parts, unroll=4):
        logical = base + lane * cutlass.Int32(8)
        col = logical % cutlass.Int32(width)
        row = (logical // cutlass.Int32(width)) % cutlass.Int32(rows)
        sub = logical // cutlass.Int32(width * rows)
        src_idx = sub * cutlass.Int32(width * rows // 2) + row * cutlass.Int32(width // 2) + swizzle_xor(row, col // cutlass.Int32(2), width // 2, 1)
        dst_idx = sub * cutlass.Int32(width * rows) + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 2)
        sf_idx = row * cutlass.Int32(sf_row_elems) + (sub * cutlass.Int32(width) + col) // cutlass.Int32(16)
        inline_ptx(
            asm,
            read_only_args=[src.base.subview(src_idx).data_ptr(), dst.base.subview(dst_idx).data_ptr(), sf.subview(sf_idx).data_ptr()],
        )
