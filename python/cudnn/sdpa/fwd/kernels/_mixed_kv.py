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


def _alu_widen(x: str, y: str, high: int, src_dtype, out_dtype, sm80: bool = False) -> str:
    """Widen FP8 bytes ``2 * high`` and ``2 * high + 1`` of ``x`` into the half pair ``y`` with integer ops and one
    exact power-of-two multiply, off the conversion pipe. The byte's exponent and mantissa land in the half's fields
    unrebiased, which scales every value (subnormals included) by 2^(src bias - dst bias); the multiply restores it.
    NaN and Inf codes may widen to finite values. ``sm80``: the BF16 multiply is ``fma.rn.bf16x2`` with a -0 addend
    (``mul.rn.bf16x2`` needs sm_90); the product is exact, so the sum is the product, signed zeros included."""
    e4m3 = src_dtype == cutlass.Float8E4M3FN
    bf16 = out_dtype == cutlass.BFloat16
    shift = (11 if e4m3 else 10) - (7 if bf16 else 10)
    exp = (127 if bf16 else 15) - (7 if e4m3 else 15)
    asm = f"prmt.b32 t, {x}, 0, {'0x3424' if high else '0x1404'};"
    if shift == 0:
        return asm.replace(" t,", f" {y},")
    asm += f" and.b32 m, t, 0x7F007F00; shr.b32 m, m, {shift}; lop3.b32 {y}, m, t, 0x80008000, 0xF8;"
    one = (exp + (127 if bf16 else 15)) << (7 if bf16 else 10)
    if sm80 and bf16:
        return asm + f" mov.b32 t, {hex(one << 16 | one)}; mov.b32 m, 0x80008000; fma.rn.bf16x2 {y}, {y}, t, m;"
    return asm + f" mov.b32 t, {hex(one << 16 | one)}; mul.rn.{'bf16x2' if bf16 else 'f16x2'} {y}, {y}, t;"


def _strided_asm(src_dtype, out_dtype, chunks: int, src_step: int, dst_step: int, via_f16: bool = False, alu: bool = False):
    """``chunks`` groups of eight elements at fixed byte steps from two base addresses ($0 source, $1 destination): every
    load first, then each group's widening and store. One asm block, because the compiler cannot hoist a shared load
    above an earlier shared store to a dynamic address, so group by group the loop would run at shared-memory latency.
    The steps are whole swizzle periods: each group's swizzled column is its lane's and the offsets are immediates.
    ``via_f16`` widens BF16 through FP16 (exact for every FP8 value): SM90 has no direct FP8 -> BF16 conversion.
    ``alu`` widens with :func:`_alu_widen` instead."""
    src = "e4m3x2" if src_dtype == cutlass.Float8E4M3FN else "e5m2x2"
    bf16 = out_dtype == cutlass.BFloat16
    dst = "bf16x2" if bf16 else "f16x2"
    via_f16 = via_f16 and bf16
    regs = ", ".join(f"x{i}" for i in range(2 * chunks))
    body = " ".join(f"ld.shared.v2.b32 {{x{2 * i}, x{2 * i + 1}}}, [$0+{i * src_step}];" for i in range(chunks))
    if alu:
        for i in range(chunks):
            for j in range(4):
                body += " " + _alu_widen(f"x{2 * i + j // 2}", f"y{j}", j % 2, src_dtype, out_dtype)
            body += f" st.shared.v4.b32 [$1+{i * dst_step}], {{y0, y1, y2, y3}};"
        return "{ .reg .b32 " + regs + ", y0, y1, y2, y3, t, m; " + body + " }"
    if bf16 and not via_f16 and (CUDA_VERSION.major, CUDA_VERSION.minor) < (13, 2):
        raise ValueError("strided FP8 widening needs the direct FP8 -> BF16 conversion (PTX 9.2, CUDA 13.2)")
    for i in range(chunks):
        body += f" mov.b32 {{p0, p1}}, x{2 * i}; mov.b32 {{p2, p3}}, x{2 * i + 1};"
        if via_f16:
            body += " " + " ".join(
                f"cvt.rn.f16x2.{src} y{j}, p{j}; mov.b32 {{lo, hi}}, y{j}; cvt.rn.bf16.f16 lo, lo; cvt.rn.bf16.f16 hi, hi; mov.b32 y{j}, {{lo, hi}};"
                for j in range(4)
            )
        else:
            body += " " + " ".join(f"cvt.rn.{dst}.{src} y{j}, p{j};" for j in range(4))
        body += f" st.shared.v4.b32 [$1+{i * dst_step}], {{y0, y1, y2, y3}};"
    return "{ .reg .b32 " + regs + ", y0, y1, y2, y3; .reg .b16 p0, p1, p2, p3" + (", lo, hi" if via_f16 else "") + "; " + body + " }"


@cute.jit
def fp8_slab_lane_offsets(dst, part, parts: cutlass.Constexpr[int]):
    """(source, destination) element offsets of this lane's first eight-element group in a slab laid out as ``dst``, for
    :func:`convert_fp8_slab`. Warp ``part`` of ``parts`` takes the 256-element groups ``part``, ``part + parts``, ...; a
    lane's later groups sit whole 8-row swizzle periods after its first in both layouts. Depends on the lane and the warp
    only, so a converter computes it once rather than per tile."""
    width = cutlass.const_expr(dst.tma_granu_elems)
    rows = cutlass.const_expr(dst.tma_subtile_stride_elems // width)
    if cutlass.const_expr((256 * parts) % (8 * width) != 0):
        raise ValueError("mixed FP8 KV: a warp's group step must be whole 8-row swizzle periods")
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    logical = part * cutlass.Int32(256) + lane * cutlass.Int32(8)
    col = logical % cutlass.Int32(width)
    row = (logical // cutlass.Int32(width)) % cutlass.Int32(rows)
    outer = (logical // cutlass.Int32(width * rows)) * cutlass.Int32(width * rows) + row * cutlass.Int32(width)
    return outer + swizzle_xor(row, col, width, 1), outer + swizzle_xor(row, col, width, 2)


@cute.jit
def convert_fp8_slab(
    src, src_off, dst, dst_off, dst_swizzle: cutlass.Constexpr[int], out_dtype: cutlass.Constexpr, chunks: cutlass.Constexpr[int], parts: cutlass.Constexpr[int]
):
    """Widen this warp's groups of the raw FP8 slab ``src`` (shared, one byte per element) into the half stage ``dst``, from
    the offsets of :func:`fp8_slab_lane_offsets`: ``chunks`` groups per asm block, every address an immediate from the two
    bases. Writes the bytes the strided :func:`convert_fp8_smem_tile` writes. Called by all 32 lanes of each of the
    ``parts`` converting warps; the caller owns publication and the raw-slot release."""
    if cutlass.const_expr(dst.tma_granu_elems * 2 != dst_swizzle):
        raise ValueError("mixed FP8 KV: destination swizzle must match the half-width TMA subtile")
    step = cutlass.const_expr(256 * parts)
    if cutlass.const_expr(dst.elems_per_stage % (chunks * step) != 0):
        raise ValueError("mixed FP8 KV: a slab must split into whole asm blocks of the converter warps' groups")
    for b in cutlass.range_constexpr(dst.elems_per_stage // (chunks * step)):
        s_ptr = src.subview(src_off + cutlass.Int32(b * chunks * step)).data_ptr()
        d_ptr = dst.base.subview(dst_off + cutlass.Int32(b * chunks * step)).data_ptr()
        inline_ptx(_strided_asm(src.dtype, out_dtype, chunks, step, 2 * step), read_only_args=[s_ptr, d_ptr])


@cute.jit
def convert_fp8_smem_tile(
    src,
    dst,
    dst_swizzle: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    chunks: cutlass.Constexpr[int] = 0,
    part=0,
    parts: cutlass.Constexpr[int] = 1,
    via_f16: cutlass.Constexpr[bool] = False,
    alu: cutlass.Constexpr[bool] = False,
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
    ``via_f16`` (strided form) widens BF16 through FP16, for targets without the direct conversion (SM90);
    ``alu`` (strided form) widens on the integer pipe (:func:`_alu_widen`).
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
            inline_ptx(_strided_asm(src.base.dtype, out_dtype, chunks, step, 2 * step, via_f16, alu), read_only_args=[s_ptr, d_ptr])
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


def _nvfp4_strided_asm(out_dtype, chunks: int, src_step: int, dst_step: int, sf_steps, via_f16: bool = False, vals: int = 8):
    """``chunks`` groups of eight e2m1 values (four bytes at ``$0 + u * src_step``, element 2i in the low nibble of byte
    i) times their block's e4m3 scale (the byte at ``$2 + sf_steps[u]``) -> eight half values at ``$1 + u * dst_step``.
    Every load first, then each group's widening and store (:func:`_strided_asm`). Each step is exact: e2m1 and e4m3
    values are half and bf16 values, and their product has at most six significant bits and lies in both ranges, so the
    packed ``mul.rn`` never rounds (FlashInfer #9290's f32 chain computes the same bits). bf16 needs the direct
    e2m1 / e4m3 -> bf16x2 conversions of PTX 9.2 (CUDA 13.2); older toolkits widen through f32. ``via_f16`` (SM90, no e2m1
    conversion): each nibble's sign and exponent-mantissa bits placed at f16 bits 15 and 9 are its value times 2^-14, so one
    exact ``mul.f16x2`` by 2^14 decodes it; the scaled f16 product then rounds exactly to bf16. ``vals == 16``: each group
    is one whole scale block (eight bytes at ``$0``), its two halves stored at ``$1`` and ``$3`` (the swizzled 16-byte
    chunks of its first and last eight values), with one scale load and conversion per block."""
    if vals not in (8, 16):
        raise ValueError("NVFP4 KV: a strided group holds 8 values or one 16-value scale block")
    halves = vals // 8
    bf16 = out_dtype == cutlass.BFloat16
    direct = not bf16 or (CUDA_VERSION.major, CUDA_VERSION.minor) >= (13, 2)
    dst = "bf16x2" if bf16 else "f16x2"
    body = "{ .reg .b32 " + ", ".join(f"x{u}" for u in range(chunks * halves)) + ", h0, h1, h2, h3, sp, y0, y1, y2, y3; "
    body += ".reg .b16 " + ", ".join(f"s{u}" for u in range(chunks)) + ", sd, sc, sx; .reg .b8 b0, b1, b2, b3; "
    body += ".reg .f32 fs, f0, f1; .reg .b16 a0, a1; .reg .b32 t, w, lo, k; "
    if via_f16:
        body += "mov.b32 k, 0x74007400; "
    for u in range(chunks):
        if halves == 2:
            body += f"ld.shared.v2.b32 {{x{2 * u}, x{2 * u + 1}}}, [$0+{u * src_step}]; "
        else:
            body += f"ld.shared.b32 x{u}, [$0+{u * src_step}]; "
        body += f"ld.shared.u8 s{u}, [$2+{sf_steps[u]}]; "
    for u in range(chunks):
        body += f"mul.lo.u16 sd, s{u}, 257; "
        body += "cvt.rn.f16x2.e4m3x2 sp, sd; " if via_f16 or not direct else f"cvt.rn.{dst}.e4m3x2 sp, sd; "
        if not via_f16 and not direct:
            body += "mov.b32 {sc, sx}, sp; cvt.f32.f16 fs, sc; "
        for half in range(halves):
            body += _nvfp4_half(f"x{halves * u + half}", out_dtype, via_f16, direct)
            body += f"st.shared.v4.b32 [${1 if half == 0 else 3}+{u * dst_step}], {{y0, y1, y2, y3}}; "
    return body + "}"


def _nvfp4_half(x, out_dtype, via_f16, direct):
    """Eight e2m1 values (the four bytes of register ``x``) times the scale pair ``sp`` (``fs`` on the f32 path) into
    ``y0 .. y3``."""
    bf16 = out_dtype == cutlass.BFloat16
    dst = "bf16x2" if bf16 else "f16x2"
    body = f"mov.b32 {{b0, b1, b2, b3}}, {x}; "
    if via_f16:
        for i in range(4):
            body += (
                f"shr.b32 t, {x}, {8 * i}; and.b32 lo, t, 15; shr.b32 t, t, 4; and.b32 t, t, 15; shl.b32 t, t, 16; "
                "or.b32 w, lo, t; and.b32 t, w, 0x00080008; shl.b32 t, t, 12; and.b32 w, w, 0x00070007; shl.b32 w, w, 9; "
                f"or.b32 h{i}, t, w; mul.rn.f16x2 h{i}, h{i}, k; mul.rn.f16x2 y{i}, h{i}, sp; "
            )
            if bf16:
                body += f"mov.b32 {{a0, a1}}, y{i}; cvt.rn.bf16.f16 a0, a0; cvt.rn.bf16.f16 a1, a1; mov.b32 y{i}, {{a0, a1}}; "
    elif direct:
        for i in range(4):
            body += f"cvt.rn.{dst}.e2m1x2 h{i}, b{i}; mul.rn.{dst} y{i}, h{i}, sp; "
    else:
        for i in range(4):
            body += (
                f"cvt.rn.f16x2.e2m1x2 h{i}, b{i}; mov.b32 {{a0, a1}}, h{i}; cvt.f32.f16 f0, a0; cvt.f32.f16 f1, a1; "
                f"mul.rn.f32 f0, f0, fs; mul.rn.f32 f1, f1, fs; cvt.rn.bf16x2.f32 y{i}, f1, f0; "
            )
    return body


def _nvfp4_sf_steps(chunks: int, step: int, width: int, rows: int, sf_row: int, swizzled: bool):
    """Byte offset of each strided group's block scale from the lane's first group's, in the staged scale rows."""
    out = []
    for u in range(chunks):
        rows_u, blocks_u = (u * step // width) % rows, (u * step // (width * rows)) * (width // 16)
        if not swizzled:
            out.append(rows_u * sf_row + blocks_u)
            continue
        # Whole 4-key groups and whole groups of ``per`` blocks keep each lane's in-group offsets.
        per = sf_row // 4
        if rows_u % 4 or blocks_u % per:
            raise ValueError("NVFP4 KV: the swizzled scale layout needs chunk steps of whole 4-key groups")
        out.append((rows_u + blocks_u // per) * sf_row)
    return tuple(out)


@cute.jit
def convert_nvfp4_smem_tile(
    src,
    dst,
    sf,
    sf_row_elems: cutlass.Constexpr[int],
    dst_swizzle: cutlass.Constexpr[int],
    out_dtype: cutlass.Constexpr,
    chunks: cutlass.Constexpr[int] = 8,
    part=0,
    parts: cutlass.Constexpr[int] = 1,
    sf_swizzled: cutlass.Constexpr[bool] = False,
    via_f16: cutlass.Constexpr[bool] = False,
    vals: cutlass.Constexpr[int] = 8,
):
    """Widen one packed-FP4 byte-TMA tile into its half MMA SMEM layout, applying the E4M3 block scales.

    ``src`` holds the tile's bytes (two elements per byte) in the same logical subtiles as ``dst``, so its TMA swizzle is
    a quarter of the destination's. ``sf`` holds the stage's block scales, key-major: ``sf_row_elems`` (D / 16) bytes per
    key, key = the destination row; ``sf_swizzled``: in the 4-token swizzle (FlashInfer's ``sf_swizzle_coord``: logical
    (key, block) at key ``(key // 4) * 4 + block // per`` and byte ``(block % per) * 4 + key % 4``, ``per`` = D / 64). Each lane widens ``chunks`` groups of eight contiguous values (one 32-bit load and one
    128-bit store each, all eight in one 16-element block) spaced ``elems_per_stage / chunks`` apart, in one asm block
    (see :func:`_strided_asm`); ``parts`` warps split the slab (warp ``part`` takes every ``parts``-th 256-element row of
    groups; with ``vals == 16`` each group is a whole 16-value scale block and a row of groups 512 elements). ``via_f16`` decodes without the e2m1 / e4m3 -> bf16 conversions, which SM90 lacks. Called by all 32 lanes of
    each converting warp after the raw tile and its scales are complete."""
    width = cutlass.const_expr(dst.tma_granu_elems)
    if cutlass.const_expr(width * 2 != dst_swizzle):
        raise ValueError("NVFP4 KV: destination swizzle must match the half-width TMA subtile")
    rows = cutlass.const_expr(dst.tma_subtile_stride_elems // width)
    step = cutlass.const_expr(dst.elems_per_stage // chunks)
    # A step of whole 8-row swizzle periods keeps every group's swizzled column its lane's, and a step that divides a
    # subtile (or a whole number of subtiles) keeps every group's scale offset a constant.
    if cutlass.const_expr(dst.elems_per_stage % chunks != 0 or step % (8 * width) != 0 or (width * rows) % step != 0 and step % (width * rows) != 0):
        raise ValueError("NVFP4 KV: strided conversion needs a step of whole 8-row swizzle periods that tiles the subtiles")
    row_elems = cutlass.const_expr(32 * vals)
    if cutlass.const_expr(vals not in (8, 16) or step % row_elems != 0 or (step // row_elems) % parts != 0):
        raise ValueError("NVFP4 KV: the strided conversion's groups must split evenly over the converter warps")
    per = cutlass.const_expr(sf_row_elems // 4)
    sf_steps = cutlass.const_expr(_nvfp4_sf_steps(chunks, step, width, rows, sf_row_elems, sf_swizzled))
    lane = cute.arch.thread_idx()[0] % cutlass.Int32(32)
    asm = cutlass.const_expr(_nvfp4_strided_asm(out_dtype, chunks, step // 2, 2 * step, sf_steps, via_f16, vals))
    for base in cutlass.range(part * row_elems, step, row_elems * parts, unroll=1):
        logical = base + lane * cutlass.Int32(vals)
        col = logical % cutlass.Int32(width)
        row = (logical // cutlass.Int32(width)) % cutlass.Int32(rows)
        sub = logical // cutlass.Int32(width * rows)
        src_idx = sub * cutlass.Int32(width * rows // 2) + row * cutlass.Int32(width // 2) + swizzle_xor(row, col // cutlass.Int32(2), width // 2, 1)
        dst_idx = sub * cutlass.Int32(width * rows) + row * cutlass.Int32(width) + swizzle_xor(row, col, width, 2)
        blk = (sub * cutlass.Int32(width) + col) // cutlass.Int32(16)
        if cutlass.const_expr(sf_swizzled):
            sf_idx = (
                ((row // cutlass.Int32(4)) * cutlass.Int32(4) + blk // cutlass.Int32(per)) * cutlass.Int32(sf_row_elems)
                + (blk % cutlass.Int32(per)) * cutlass.Int32(4)
                + row % cutlass.Int32(4)
            )
        else:
            sf_idx = row * cutlass.Int32(sf_row_elems) + blk
        args = [src.base.subview(src_idx).data_ptr(), dst.base.subview(dst_idx).data_ptr(), sf.subview(sf_idx).data_ptr()]
        if cutlass.const_expr(vals == 16):
            # The block's last eight values: the next 16-byte chunk of the row before the swizzle.
            dst_hi = sub * cutlass.Int32(width * rows) + row * cutlass.Int32(width) + swizzle_xor(row, col + cutlass.Int32(8), width, 2)
            args.append(dst.base.subview(dst_hi).data_ptr())
        inline_ptx(asm, read_only_args=args)
