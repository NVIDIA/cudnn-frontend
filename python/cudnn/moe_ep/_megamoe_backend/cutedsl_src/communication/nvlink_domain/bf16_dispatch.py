# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Warp-local receive-side BF16 to block-scaled MXFP8 conversion."""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, dsl_user_op

from ...helpers.mxfp8_col_requant import bits_f32, cvt_dn_fp8x2_portable, e8m0_raw_from_bf16, max_xorsign_abs_bf16x2
from ...helpers.ptx_helpers import cp_async_bulk_s2g, tma_load_1d


@cute.jit
def e8m0_reciprocal_f32(raw: Int32) -> Float32:
    """Return the exact FP32 reciprocal of an E8M0 raw scale byte."""
    return bits_f32(
        cutlass.max(
            (Int32(254) - (Int32(raw) & Int32(0xFF))) << Int32(23),
            Int32(0x400000),
        )
    )


@cute.jit
def issue_chunk(stage, address, barrier, size_bytes: cutlass.Constexpr):
    with cute.arch.elect_one():
        cute.arch.mbarrier_arrive_and_expect_tx(barrier, Int32(size_bytes))
        tma_load_1d(stage, address, barrier, Int32(size_bytes))


@dsl_user_op
def pack_scaled_four(a, b, c, d, inv, fp8_type, *, loc=None, ip=None):
    """Scale four FP32 lanes in packed pairs and round into one FP8x4 store word."""
    fmt = "e4m3x2" if fp8_type is cutlass.Float8E4M3FN else "e5m2x2"
    return Int32(llvm.inline_asm(
        T.i32(), [Float32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c, d, inv)],
        "{ .reg .b64 ab, cd, scale; .reg .f32 a0,a1,c0,c1; .reg .b16 p,q; "
        "mov.b64 ab, {$1,$2}; mov.b64 cd, {$3,$4}; mov.b64 scale, {$5,$5}; "
        "mul.rn.f32x2 ab, ab, scale; mul.rn.f32x2 cd, cd, scale; "
        "mov.b64 {a0,a1}, ab; mov.b64 {c0,c1}, cd; "
        f"cvt.rn.satfinite.{fmt}.f32 p, a1,a0; cvt.rn.satfinite.{fmt}.f32 q, c1,c0; "
        "mov.b32 $0,{p,q}; }", "=r,f,f,f,f,f", has_side_effects=False,
        is_align_stack=False, asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip,
    ))


@cute.jit
def quantize_half_block(words, encoded, fp8_type: cutlass.Constexpr, exponent: cutlass.Constexpr, packed_cvt: cutlass.Constexpr = False, lane_mask=0xffffffff):
    """Two neighboring lanes share a K32 scale and each produce 16 contiguous bytes."""
    peak = words[0]
    for i in cutlass.range_constexpr(1, 8):
        peak = max_xorsign_abs_bf16x2(peak, words[i], propagate_nan=True)
    peak = max_xorsign_abs_bf16x2(peak, Int32(cute.arch.shuffle_sync_bfly(peak, offset=1, mask=lane_mask)), propagate_nan=True)
    peak = max_xorsign_abs_bf16x2(peak, (peak >> Int32(16)) & Int32(0xffff), propagate_nan=True)
    raw = e8m0_raw_from_bf16(peak & Int32(0x7fff), exponent)
    inv = e8m0_reciprocal_f32(raw)
    for i in cutlass.range_constexpr(4):
        if cutlass.const_expr(packed_cvt):
            a, b = words[2 * i], words[2 * i + 1]
            encoded[i] = pack_scaled_four(bits_f32(a << Int32(16)), bits_f32(a & Int32(-65536)),
                                          bits_f32(b << Int32(16)), bits_f32(b & Int32(-65536)), inv, fp8_type)
        else:
            lo = cvt_dn_fp8x2_portable(words[2 * i], inv, inv, fp8_type)
            hi = cvt_dn_fp8x2_portable(words[2 * i + 1], inv, inv, fp8_type)
            encoded[i] = lo | (hi << Int32(16))
    return raw


@cute.jit
def quantize_fanout_tile(stage, encoded_stage, scale_stage, lane, width: cutlass.Constexpr,
                         fp8_type: cutlass.Constexpr, exponent: cutlass.Constexpr, in_place: cutlass.Constexpr = False,
                         packed_cvt: cutlass.Constexpr = False, direct: cutlass.Constexpr = False):
    """Produce shared FP8 and K32 scales for all local routes of a unique peer input."""
    wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
    words = cute.make_rmem_tensor((8,), Int32)
    encoded = cute.make_rmem_tensor((4,), Int32)
    for stripe in cutlass.range_constexpr(width // 512):
        start = Int32(stripe * 512) + lane * Int32(16)
        source = cute.make_ptr(Int32, (stage + start).toint(), cute.AddressSpace.smem, assumed_align=16)
        for quad in cutlass.range_constexpr(2):
            cute.copy(wide, cute.make_tensor(source + quad * 4, cute.make_layout((4,))),
                      cute.make_tensor(words.iterator + quad * 4, cute.make_layout((4,))))
        if cutlass.const_expr(in_place):
            # All lanes finish loading BF16 before the low half is reused.
            cute.arch.sync_warp()
        raw = quantize_half_block(words, encoded, fp8_type, exponent, packed_cvt)
        if cutlass.const_expr(direct):
            dest = cute.make_ptr(Int32, (encoded_stage.iterator + start).toint(), cute.AddressSpace.gmem, assumed_align=16)
        else:
            dest = cute.make_ptr(Int32, (encoded_stage.iterator + start).toint(), cute.AddressSpace.smem, assumed_align=16)
        cute.copy(wide, encoded, cute.make_tensor(dest, cute.make_layout((4,))))
        packed = raw << (((lane >> Int32(1)) & Int32(3)) * Int32(8))
        for shift in cutlass.range_constexpr(1, 3):
            packed |= Int32(cute.arch.shuffle_sync_bfly(packed, offset=1 << shift))
        if (lane & Int32(7)) == Int32(0):
            word = Int32(stripe * 4) + (lane >> Int32(3))
            if cutlass.const_expr(direct):
                scale_stage[word * Int32(128)] = packed
            else:
                scale_stage[word] = packed
    if cutlass.const_expr(not direct):
        cute.arch.fence_proxy("async.shared", space="cta")
    cute.arch.sync_warp()


@cute.jit
def save_row_tile(stage, data, scales, pool_row, sf_row, column, valid, lane,
                  rows: cutlass.Constexpr, width: cutlass.Constexpr, hidden: cutlass.Constexpr,
                  fp8_type: cutlass.Constexpr, exponent: cutlass.Constexpr, packed_cvt: cutlass.Constexpr = False):
    """Eight lanes encode each K128 row stripe. Four rows advance together across the warp."""
    words = cute.make_rmem_tensor((8,), Int32)
    encoded = cute.make_rmem_tensor((4,), Int32)
    read = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
    write = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
    half = lane & Int32(7)
    for item in cutlass.range_constexpr(rows // 4):
        row = Int32(4 * item) + (lane >> Int32(3))
        safe = cutlass.min(row, valid - Int32(1))
        for atom in cutlass.range_constexpr(width // 128):
            start = Int32(atom * 128) + half * Int32(16)
            source = cute.make_ptr(Int32, (stage + safe * Int32(width) + start).toint(),
                                   cute.AddressSpace.smem, assumed_align=16)
            for quad in cutlass.range_constexpr(2):
                tile = cute.make_tensor(source + quad * 4, cute.make_layout((4,)))
                cute.copy(read, tile, cute.make_tensor(words.iterator + quad * 4, cute.make_layout((4,))))
            raw = quantize_half_block(words, encoded, fp8_type, exponent, packed_cvt)
            packed = raw << ((half >> Int32(1)) * Int32(8))
            for shift in cutlass.range_constexpr(1, 3):
                packed |= Int32(cute.arch.shuffle_sync_bfly(packed, offset=1 << shift))
            if row < valid:
                dst = data + Int64(pool_row + row) * Int64(hidden) + Int64(column + start)
                aligned = cute.make_ptr(Int32, dst.toint(), cute.AddressSpace.gmem, assumed_align=16)
                cute.copy(write, encoded, cute.make_tensor(aligned, cute.make_layout((4,))))
                if half == Int32(0):
                    sf = cute.domain_offset((Int64(sf_row + row), column + Int32(atom * 128)), scales).iterator
                    cute.arch.store(cute.recast_ptr(sf, dtype=Int32), packed)


@cute.jit
def pull_vector_row(address, original, destination, scales, lane, hidden: cutlass.Constexpr,
                    fp8_type: cutlass.Constexpr, exponent: cutlass.Constexpr):
    """Pull a coalesced 512-element stripe, save BF16, and quantize adjacent lane pairs."""
    wide = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=256)
    narrow = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Int32, num_bits_per_copy=128)
    words = cute.make_rmem_tensor((8,), Int32)
    encoded = cute.make_rmem_tensor((4,), Int32)
    for stripe in cutlass.range(hidden // 512, unroll=2):
        element = stripe * Int32(512) + lane * Int32(16)
        remote = cute.make_ptr(Int32, address + Int64(2 * element), cute.AddressSpace.gmem, assumed_align=32)
        cute.copy(wide, cute.make_tensor(remote, cute.make_layout((8,))), words)
        if cutlass.const_expr(original is not None):
            saved = cute.make_ptr(Int32, original.toint() + Int64(2 * element), cute.AddressSpace.gmem, assumed_align=32)
            cute.copy(wide, words, cute.make_tensor(saved, cute.make_layout((8,))))
        raw = quantize_half_block(words, encoded, fp8_type, exponent)
        out = cute.make_ptr(Int32, destination.toint() + Int64(element), cute.AddressSpace.gmem, assumed_align=16)
        cute.copy(narrow, encoded, cute.make_tensor(out, cute.make_layout((4,))))
        packed = raw << (((lane >> Int32(1)) & Int32(3)) * Int32(8))
        for distance in cutlass.range_constexpr(1, 3):
            packed |= Int32(cute.arch.shuffle_sync_bfly(packed, offset=1 << distance))
        if (lane & Int32(7)) == Int32(0):
            scales[(stripe * Int32(4) + (lane >> Int32(3))) * Int32(128)] = packed
    cute.arch.fence_acq_rel_gpu()
    cute.arch.fence_proxy("async.global")
    cute.arch.sync_warp()


@cute.jit
def quantize_chunk(stage, quant_stage, destination, scales, lane, chunk_size: cutlass.Constexpr,
                   fp8_type: cutlass.Constexpr, exponent: cutlass.Constexpr,
                   scale_stride: cutlass.Constexpr = 128, emit_bulk: cutlass.Constexpr = True,
                   packed_stage: cutlass.Constexpr = False):
    """Produce four scale bytes and 128 FP8 values per K atom."""
    elements = cute.make_tensor(stage, cute.make_layout((chunk_size,)))
    pairs = cute.make_tensor(cute.recast_ptr(stage, dtype=Int32), cute.make_layout((chunk_size // 2,)))
    data_words = cute.make_tensor(cute.recast_ptr(destination, dtype=Int32), cute.make_layout((chunk_size // 4,)))
    scale_word = Int32(0)
    for atom in cutlass.range_constexpr(chunk_size // 128):
        packed_scale = Int32(0)
        if cutlass.const_expr(quant_stage is None or packed_stage):
            # Four adjacent BF16 per lane. Eight lanes jointly reduce one K32 block.
            word = Int32(atom * 64) + lane * Int32(2)
            lo, hi = pairs[word], pairs[word + Int32(1)]
            peak = max_xorsign_abs_bf16x2(lo, hi, propagate_nan=True)
            peak = max_xorsign_abs_bf16x2(peak, (peak >> Int32(16)) & Int32(0xFFFF), propagate_nan=True)
            for bit in cutlass.range_constexpr(3):
                peak = max_xorsign_abs_bf16x2(
                    peak, Int32(cute.arch.shuffle_sync_bfly(peak, offset=Int32(1 << bit))), propagate_nan=True
                )
            raw = e8m0_raw_from_bf16(peak & Int32(0x7FFF), exponent)
            inv = e8m0_reciprocal_f32(raw)
            qlo = cvt_dn_fp8x2_portable(lo, inv, inv, fp8_type)
            qhi = cvt_dn_fp8x2_portable(hi, inv, inv, fp8_type)
            data_words[Int32(atom * 32) + lane] = (qlo & Int32(0xFFFF)) | (qhi << Int32(16))
            packed_scale = raw << ((lane >> Int32(3)) * Int32(8))
            for bit in cutlass.range_constexpr(3, 5):
                packed_scale |= Int32(cute.arch.shuffle_sync_bfly(packed_scale, offset=Int32(1 << bit)))
        else:
            # With a single receive stage, coalesce the warp's FP8 writes into one bulk store.
            for bank in cutlass.range_constexpr(4):
                idx = Int32(atom * 128 + bank * 32) + lane
                value = Float32(elements[idx])
                maximum = Float32(cute.arch.warp_redux_sync(value, "fmax", abs=True, nan=True))
                peak = Int32(llvm.bitcast(T.i32(), maximum.ir_value())) >> Int32(16)
                raw = e8m0_raw_from_bf16(peak, exponent)
                quant_stage[idx] = (value * e8m0_reciprocal_f32(raw)).to(fp8_type)
                packed_scale |= raw << Int32(bank * 8)
        if lane == Int32(atom):
            scale_word = packed_scale

    if lane < Int32(chunk_size // 128):
        # In the 32x4x4 E8M0 layout one packed K-atom advances by 512 bytes.
        scales[lane * Int32(scale_stride)] = scale_word
    if cutlass.const_expr(quant_stage is not None):
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        if cutlass.const_expr(emit_bulk):
            with cute.arch.elect_one():
                cp_async_bulk_s2g(destination, quant_stage.iterator, Int32(chunk_size))
    cute.arch.sync_warp()
